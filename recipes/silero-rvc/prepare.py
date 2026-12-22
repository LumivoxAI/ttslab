"""Capture aligned Silero inputs and frozen RVC teacher targets."""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

from paths import DATA, ROOT
from teacher import Engine, _source, context_pcm
from lumivox_ttslab.silero import SileroTTS
from lumivox_ttslab._silero_context import SuffixModel

HERE = Path(__file__).resolve().parent
with gzip.open(HERE / "split.json.gz", "rt", encoding="utf-8") as file:
    SPLIT = json.load(file)


class Tap:
    """Expose the Silero acoustic features used to synthesize its waveform."""

    def __init__(self, model):
        self.model = model
        graph = model.graph.copy()
        output = next(graph.outputs()).node()
        audio, _ = output.inputs()
        states = list(audio.node().inputs())[1]
        graph.registerOutput(states)
        graph.makeMultiOutputIntoTuple()
        graph.lint()
        self.forward = torch._C._create_function_from_graph("capture", graph)
        self.defaults = {
            arg.name: arg.default_value for arg in model.forward.schema.arguments if arg.has_default_value()
        }

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, **kwargs):
        result, states = self.forward(self.model, **(self.defaults | kwargs))
        self.states = states[0].T.cpu().contiguous()
        return result


class Continuation(SuffixModel):
    """Keep the same acoustic plan that the production suffix vocoder consumes."""

    def __init__(self, package):
        super().__init__(package)
        plan = self.plan

        def record(*args, **kwargs):
            self.states, durations = plan(*args, **kwargs)
            return self.states, durations

        self.plan = record


@torch.inference_mode()
def capture(tts, teacher, ctx, tap, text, left=None):
    states = None
    if left:
        torch.manual_seed(42)
        suffix = tts._suffix
        suffix.states = None
        pcm = tts._continuation("xenia", left, text)
        n = len(pcm) // 600
        if suffix.states is not None and n < suffix.states.size(-1):
            states = suffix.states[0, :, -n:].T.contiguous().cpu()
    if states is None:
        # Unaligned joins fall back to the same isolated utterance as production.
        torch.manual_seed(42)
        models = tts._russian.packages[0].models
        models[0] = tap
        try:
            (pcm,) = tts.synthesize(text, ru_voice="xenia")
        finally:
            models[0] = tap.model
        states = tap.states
    if len(pcm) != 600 * len(states):
        raise ValueError(f"Unaligned Silero capture: {text}")
    audio = np.pad(_source(pcm, 24000), 16000, mode="reflect")
    hz = teacher.predictor.infer_from_audio(audio, thred=0.03)
    local = torch.from_numpy(audio)[None].cuda()
    content = teacher.encoder(local).last_hidden_state[0]
    stop = (len(audio) - 16000 - 200 + 319) // 320
    extended = torch.cat((local[:, :-16000], ctx), 1)
    content[50:stop] = teacher.encoder(extended).last_hidden_state[0, 50:stop]
    f0 = torch.from_numpy(hz[: 2 * len(content)].astype(np.float32))
    assert len(f0) == 2 * len(content)
    assert len(content) == (len(states) * 200 + 31600) // 320 + 1
    return dict(states=states, content=content.cpu(), f0=f0)


def output_root(smoke):
    return ROOT.parent / f"{ROOT.name}-smoke" if smoke else ROOT


@torch.inference_mode()
def prepare(smoke=False):
    run = output_root(smoke)
    run.mkdir(parents=True, exist_ok=True)
    split = dict(SPLIT)
    if smoke:
        split["left"] = dict(list(split["left"].items())[:16])
        split["train"] = split["train"][:112] + list(split["left"])
        split["dev"] = split["dev"][:8]
    manifest = run / "split.json"
    encoded = json.dumps(split, ensure_ascii=False, indent=2)
    if manifest.exists() and manifest.read_text() != encoded:
        raise ValueError(f"Split mismatch in {run}; refusing to mix captured data")
    manifest.write_text(encoded)
    teacher = Engine(DATA / "model/rvc", "cuda")
    with SileroTTS(DATA / "model/silero-tts/v5_6_ru.pt", device="cuda") as tts:
        torch.manual_seed(42)
        ctx = teacher.prepare_context(context_pcm(tts), 24000)
        package = tts._russian.packages[0]
        tap = Tap(package.models[0])
        tts._suffix = Continuation(package)
        start = time.perf_counter()
        for name in ("dev", "train"):
            for offset in range(0, len(split[name]), 64):
                path = run / f"{name}-{offset:04}.pt"
                if path.exists():
                    continue
                rows = [
                    capture(tts, teacher, ctx, tap, text, split["left"].get(text))
                    for text in split[name][offset : offset + 64]
                ]
                tmp = path.with_suffix(".tmp")
                torch.save(rows, tmp)
                tmp.replace(path)
                print(name, offset + len(rows), round(time.perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="capture a small real-data run under run-smoke")
    prepare(parser.parse_args().smoke)
