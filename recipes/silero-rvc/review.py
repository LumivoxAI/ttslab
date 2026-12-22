"""Compare a new W640 against frozen teachers with identical generator noise."""

import argparse
import json
import secrets
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from lumivox_ttslab._rvc import Engine, Model
from lumivox_ttslab.loudness import measure_loudness
from lumivox_ttslab.rvc import Precision
from lumivox_ttslab.silero import SileroTTS

from assets import digest
from export import package
from paths import DATA, ROOT
from prepare import Tap, capture
from teacher import Engine as Teacher
from teacher import context_pcm


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", ""))
        f.writeframes(pcm)


def paired(pcms):
    levels = [measure_loudness(p, sample_rate=24000) for p in pcms]
    samples = [np.frombuffer(p, "<i2").astype(float) for p in pcms]
    target = min([-22] + [level + min(12, 20 * np.log10(29000 / abs(s).max())) for level, s in zip(levels, samples)])
    gains = target - np.asarray(levels)
    # Integrated gating can change after gain. Attenuate only, always from original samples.
    for _ in range(8):
        result = [np.rint(s * 10 ** (gain / 20)).astype("<i2").tobytes() for s, gain in zip(samples, gains)]
        measured = np.array([measure_loudness(p, sample_rate=24000) for p in result])
        if np.ptp(measured) < 0.1:
            return result
        gains -= measured - measured.min()
    raise ValueError(f"Loudness mismatch after level matching: {measured}")


def feature_scores(truth, pred):
    c, hz = pred
    ref = truth["f0"][100:-100]
    voiced = ref > 0
    hz = hz.flatten().cpu()[100:-100]
    return [
        torch.cosine_similarity(c[0, 50:-50].cpu(), truth["content"][50:-50], dim=-1).mean().item(),
        ((hz > 0) != voiced).float().mean().item(),
        (hz[voiced] - ref[voiced]).abs().mean().item(),
    ]


def export_pairs(out, examples):
    rng = secrets.SystemRandom()
    order = {}
    for voice, _, _ in examples:
        order.setdefault(voice, []).append(0)
    for group in order.values():
        assert len(group) % 2 == 0
        group[::2] = [1] * (len(group) // 2)
        rng.shuffle(group)
    out.mkdir()
    trials, sides = [], []
    for j, (voice, text, pcms) in enumerate(examples):
        side = order[voice].pop()
        sides.append(side)
        pair = paired(pcms)
        for k, label in enumerate("AB"):
            write_wav(out / f"{j}-{label}.wav", pair[k ^ side])
        trials.append(dict(voice=voice, text=text))
    (out.parent / "key.json").write_text(json.dumps(sides))
    (out / "index.html").write_bytes(Path(__file__).with_name("listen.html").read_bytes())
    (out / "trials.json").write_text(json.dumps(trials, ensure_ascii=False))


@torch.inference_mode()
@torch.inference_mode()
def evaluate(run, checkpoint, out):
    split = json.loads((run / "split.json").read_text())
    package(checkpoint, out / "bridge")
    engine = Engine(out, "cuda")
    models = DATA / "model"
    teacher = Teacher(models / "rvc", "cuda")
    with SileroTTS(models / "silero-tts/v5_6_ru.pt", device="cuda") as tts:
        torch.manual_seed(42)
        context = teacher.prepare_context(context_pcm(tts), 24000)
        modules = tts._russian.packages[0].models
        tap = Tap(modules[0])
        scores, examples = [], []
        for text in split["test"]:
            row = capture(tts, teacher, context, tap, text)
            scores.append(feature_scores(row, engine.bridge.predict(row["states"].cuda())))
        for voice, texts in split["listen"].items():
            model = Model(models / "rvc/voices" / voice, engine.device, 0, 0, 0.5, Precision.AMP_FP16)
            for text in texts:
                row = capture(tts, teacher, context, tap, text)
                model.generator.rng.manual_seed(42)
                reference = engine.decode(model, row["content"][None].cuda(), row["f0"][None].cuda(), lambda: None)
                model.generator.rng.manual_seed(42)
                candidate = engine.synthesize(model, row["states"].cuda(), lambda: None)
                if len(reference) != len(candidate):
                    raise ValueError("Mismatched paired durations")
                examples.append((voice, text, (reference, candidate)))
    report = dict(zip(("cosine", "voicing_error", "voiced_hz_mae"), np.mean(scores, axis=0).tolist()))
    (out / "scores.json").write_text(json.dumps(report, allow_nan=False))
    print(report)
    export_pairs(out / "public", examples)
    (out / "checkpoint.sha256").write_text(digest(checkpoint) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args().smoke
    run = ROOT.with_name("run-smoke") if smoke else ROOT
    checkpoint = run / ("stage2/bridge.pt" if smoke else "final/bridge.pt")
    review = run / "review"
    if review.exists() and not smoke:
        if digest(checkpoint) != (review / "checkpoint.sha256").read_text().strip():
            raise FileExistsError(f"Archive the previous review first: {review}")
        print((review / "scores.json").read_text())
    else:
        with TemporaryDirectory(dir=run) as tmp:
            out = Path(tmp) / "review"
            evaluate(run, checkpoint, out)
            if not smoke:
                out.rename(review)
