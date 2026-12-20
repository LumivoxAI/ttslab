"""Full-data replay fine-tuning with dev-selected EMA weights."""

import json
import math
import random
import time

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from lumivox_ttslab._rvc_bridge import Bridge
from quality import Dev, Packed, metrics, rank, update


def fit_second(run, split, steps, smoke=False):
    torch.manual_seed(2027)
    boundary = min(9216, len(split["train"])) if not smoke else max(64, (len(split["train"]) // 128) * 64)
    replay = Packed(run, split, 0, boundary)
    fresh = Packed(run, split, boundary)
    dev = Dev(run, split)
    source = torch.load(run / "stage1/bridge.pt", weights_only=True, map_location="cpu")
    architecture = source["architecture"]
    model = Bridge(**architecture).cuda()
    model.load_state_dict(source["weights"])
    del source
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.98))
    ema.update_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), fused=True, weight_decay=0.01)
    replay_batches = replay.batches(2027)
    fresh_batches = fresh.batches(2028)
    rng = random.Random(2027)
    out = run / "stage2"
    out.mkdir(parents=True, exist_ok=True)
    history, best, anchor = [], math.inf, math.inf
    last_change = 0
    start = time.perf_counter()
    interval = 10 if smoke else 1000
    for step in range(steps + 1):
        if step:
            decay = (1 + math.cos(math.pi * min(step / max(steps // 2, 1), 1))) / 2
            optimizer.param_groups[0]["lr"] = (8e-6 + 9.2e-5 * decay) * min(step / 250, 1)
            batch = next(replay_batches if rng.random() < 0.45 else fresh_batches)
            loss = update(model, optimizer, batch)
            if step % 5 == 0:
                ema.update_parameters(model)
        if step % interval and step != steps:
            continue
        candidates = [("initial", model)] if step == 0 else [("raw", model), ("ema", ema.module)]
        for label, candidate in candidates:
            score = metrics(candidate, dev)
            value = rank(score)
            if not math.isfinite(value):
                raise ValueError("Non-finite dev metrics")
            record = dict(
                score,
                step=step,
                label=label,
                rank=value,
                seconds=time.perf_counter() - start,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
            if step:
                record["loss"] = loss
            history.append(record)
            if value < best:
                best = value
                tmp = out / "bridge.tmp"
                torch.save(dict(architecture=architecture, weights=candidate.state_dict(), label=label, step=step), tmp)
                tmp.replace(out / "bridge.pt")
            print("stage2", record, flush=True)
        (out / "metrics.json").write_text(json.dumps(history, indent=2))
        if best < anchor - 0.0002:
            last_change, anchor = step, best
        if not smoke and step >= 18000 and step - last_change >= 4000:
            print("Plateau", last_change, step, flush=True)
            break
    return out / "bridge.pt"
