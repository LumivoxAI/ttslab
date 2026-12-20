"""W640 distillation batches and held-out quality measurements."""

import json
import math
import random
import time

import torch
from torch.nn import functional as F

from lumivox_ttslab._rvc_bridge import Bridge, inputs


class Packed:
    """Store packed utterances and sample padded length buckets without copying corpus data."""

    def __init__(self, run, split, start=0, stop=None, *, device="cpu"):
        stop = len(split["train"]) if stop is None else stop
        lengths, chunks = [], []
        for offset in range(start, stop, 64):
            rows = torch.load(run / f"train-{offset:04}.pt", weights_only=True)
            if offset + len(rows) > stop:
                rows = rows[: stop - offset]
            utterances = []
            for row in rows:
                x = inputs(row["states"])
                y = torch.cat((row["content"], row["f0"].view(-1, 2)), dim=1)
                if len(x) != len(y):
                    raise ValueError(f"Input/target length mismatch at train row {offset}")
                lengths.append(len(x))
                utterances.append(torch.cat((x, y), dim=1))
            if utterances:
                chunks.append(torch.cat(utterances).half())
        if len(lengths) != stop - start:
            raise ValueError(f"Expected {stop - start} training rows, got {len(lengths)}")
        self.frames = torch.empty((sum(lengths), 1157), dtype=torch.float16, device=device)
        position = 0
        for chunk in chunks:
            self.frames[position : position + len(chunk)].copy_(chunk)
            position += len(chunk)
        self.length = torch.tensor(lengths, device=device)
        self.offset = self.length.cumsum(0) - self.length
        self.buckets = {}
        for index, length in enumerate(lengths):
            self.buckets.setdefault((length + 63) // 64 * 64, []).append(index)
        print("train", len(lengths), "frames", position, flush=True)

    def batches(self, seed=42):
        rng = random.Random(seed)
        while True:
            queue = []
            for limit, ids in self.buckets.items():
                rng.shuffle(ids)
                count = max(1, 5376 // limit)
                queue.extend((limit, ids[i : i + count]) for i in range(0, len(ids), count))
            rng.shuffle(queue)
            for limit, ids in queue:
                ids = torch.tensor(ids, device=self.frames.device)
                pos = torch.arange(limit, device=self.frames.device)[None]
                length = self.length[ids, None]
                index = self.offset[ids, None] + torch.minimum(pos, length - 1)
                frames = self.frames[index]
                x, y = frames.cuda(non_blocking=True).float().split((387, 770), -1)
                pos = pos.cuda(non_blocking=True)
                length = length.cuda(non_blocking=True)
                yield x, y, pos < length, (pos >= 50) & (pos < length - 50)


class Dev:
    def __init__(self, run, split):
        self.rows = []
        for offset in range(0, len(split["dev"]), 64):
            self.rows.extend(torch.load(run / f"dev-{offset:04}.pt", weights_only=True))
        if len(self.rows) != len(split["dev"]):
            raise ValueError("Development capture count does not match split")


def objective(pred, y, valid, inside):
    content, voice, pitch = pred
    target, hz = y.split((768, 2), -1)
    voiced = hz > 0
    log_f0 = (hz.clamp_min(1) / 200).log() * 5
    diff = content - target
    features = diff.abs().mean(-1) + 1 - F.cosine_similarity(content, target, dim=-1)
    features = features + 0.3 * diff.square().mean(-1)
    bce = F.binary_cross_entropy_with_logits(voice, voiced.float(), reduction="none")
    f0 = F.smooth_l1_loss(pitch, log_f0, beta=0.15, reduction="none") * voiced
    cost = features + (bce + 0.5 * f0).mean(-1)
    weight = valid.float() + 4 * inside
    return (cost * weight).sum() / weight.sum()


@torch.inference_mode()
def metrics(model, dev):
    totals = torch.zeros(6, device="cuda")
    for offset in range(0, len(dev.rows), 16):
        rows = dev.rows[offset : offset + 16]
        xs = [inputs(row["states"]) for row in rows]
        ys = [torch.cat((row["content"], row["f0"].view(-1, 2)), 1) for row in rows]
        length = torch.tensor([len(x) for x in xs], device="cuda")
        width = int(length.max())
        x = torch.zeros(len(rows), width, 387, device="cuda")
        y = torch.zeros(len(rows), width, 770, device="cuda")
        for i, (xi, yi) in enumerate(zip(xs, ys)):
            x[i, : len(xi)] = xi.cuda()
            y[i, : len(yi)] = yi.cuda()
        pos = torch.arange(width, device="cuda")[None]
        valid = pos < length[:, None]
        mask = (pos >= 50) & (pos < length[:, None] - 50)
        content, voice, pitch = model(x, valid)
        target, hz = y.split((768, 2), -1)
        voiced = hz > 0
        err = ((pitch / 5).exp() * 200 - hz).abs()
        totals += torch.stack(
            (
                mask.sum(),
                F.cosine_similarity(content, target, dim=-1)[mask].sum(),
                ((voice > 0) != voiced)[mask].sum(),
                voiced[mask].sum(),
                err[mask.unsqueeze(-1) & voiced].sum(),
                (content - target).abs().mean(-1)[mask].sum(),
            )
        )
    count, cosine, errors, voiced_count, freq, mae = totals.tolist()
    return dict(cosine=cosine / count, voicing_error=errors / (2 * count), hz_mae=freq / voiced_count, l1=mae / count)


def rank(score):
    return 1 - score["cosine"] + score["voicing_error"] + score["hz_mae"] / 200 + score["l1"]


def update(model, optimizer, batch):
    x, y, valid, inside = batch
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(x, valid)
    loss = objective(pred, y, valid, inside)
    residual = pred[0] - y[:, :, :768]
    delta = residual.diff(dim=1).abs().mean(-1)
    weight = valid[:, 1:].float() + 4 * inside[:, 1:]
    loss = loss + 0.35 * (delta * weight).sum() / weight.sum()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
    optimizer.step()
    return loss.item()


def fit_first(run, split, steps, smoke=False):
    torch.manual_seed(42)
    boundary = min(9216, len(split["train"])) if not smoke else max(64, (len(split["train"]) // 128) * 64)
    train = Packed(run, split, stop=boundary)
    dev = Dev(run, split)
    model = Bridge(width=640, attention=True).cuda()
    std, mean = torch.std_mean(train.frames[::16, :387].float(), dim=0)
    model.mean.copy_(mean)
    model.scale.copy_(std.clamp_min(1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), fused=True, weight_decay=0.01)
    batches = train.batches()
    out = run / "stage1"
    out.mkdir(parents=True, exist_ok=True)
    history, best = [], math.inf
    start = time.perf_counter()
    interval = 10 if smoke else 1000
    for step in range(1, steps + 1):
        optimizer.param_groups[0]["lr"] = 0.0006 * min(step / 400, 1) * (0.52 + 0.48 * math.cos(math.pi * step / steps))
        loss = update(model, optimizer, next(batches))
        if step % interval and step != steps:
            continue
        score = metrics(model, dev)
        score.update(
            step=step,
            loss=loss,
            seconds=time.perf_counter() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        value = rank(score)
        if not math.isfinite(value):
            raise ValueError("Non-finite dev metrics")
        history.append(score)
        if value < best:
            best = value
            tmp = out / "bridge.tmp"
            torch.save(dict(architecture=dict(width=640, attention=True), weights=model.state_dict()), tmp)
            tmp.replace(out / "bridge.pt")
        (out / "metrics.json").write_text(json.dumps(history, indent=2))
        print("stage1", score, flush=True)
    return out / "bridge.pt"
