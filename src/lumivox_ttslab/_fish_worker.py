"""Private Fish 1.5 subprocess: isolate upstream imports, RNG, and CUDA state."""

import sys
import json
import random
from typing import Any
from pathlib import Path
from importlib import import_module
from itertools import batched
from collections import defaultdict
from multiprocessing.connection import Connection

import numpy as np
import torch

from .fish import MAX_TOKENS, FishSpeechTTS
from ._fish_graph import FishGraph

type Request = tuple[str, int, float, float, float]


def _pcm(codec: Any, codes: torch.Tensor) -> bytes:
    frames = codes.shape[1]
    if frames >= MAX_TOKENS - 1:
        return b"limit"
    if not frames:
        return b""
    audio, _ = codec.decode(indices=codes[None], feature_lengths=torch.tensor([frames], device="cuda"))
    samples = audio[0, 0].float().cpu().numpy()
    if not np.isfinite(samples).all():
        return b""
    pcm: np.ndarray[Any, np.dtype[np.int16]] = np.rint(samples * 32768).clip(-32768, 32767).astype("<i2")
    return pcm.tobytes() if pcm.any() else b""


def _batch(channel: Connection, graph: FishGraph, codec: Any, rows: list[Request]) -> None:
    buckets: dict[tuple[int, float, float, float], list[int]] = defaultdict(list)
    prompts = []
    for i, (text, _, temp, top_p, penalty) in enumerate(rows):
        prompt = graph.encode(text)
        size = prompt.size(1)
        if size > graph.max_prompt:
            channel.send_bytes(b"too-long")
            return
        prompts.append(prompt)
        buckets[size, temp, top_p, penalty].append(i)
    # Each input index fits in a byte. Send the permutation before streaming the clips.
    channel.send_bytes(bytes(i for indices in buckets.values() for i in indices))
    for (_, temp, top_p, penalty), indices in buckets.items():
        for group in batched(indices, graph.width):
            codes = graph.generate([prompts[i] for i in group], [rows[i][1] for i in group], temp, top_p, penalty)
            for clip in codes:
                channel.send_bytes(_pcm(codec, clip) if clip.size(1) else b"limit")


def _serial(channel: Connection, generator: Any, model: Any, step: Any, codec: Any, rows: list[Request]) -> None:
    channel.send_bytes(bytes(range(len(rows))))
    for text, seed, temp, top_p, penalty in rows:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        # Empty lists, unlike None, retain the CLI system message without an audio reference.
        sample, end = generator.generate_long(
            model=model,
            device="cuda",
            decode_one_token=step,
            text=text,
            prompt_text=[],
            prompt_tokens=[],
            iterative_prompt=False,
            max_new_tokens=MAX_TOKENS,
            temperature=temp,
            top_p=top_p,
            repetition_penalty=penalty,
        )
        if sample.action != "sample" or end.action != "next":
            raise RuntimeError("Unexpected Fish response")
        channel.send_bytes(_pcm(codec, sample.codes))


def _run(channel: Connection, path: Path, device: str, mode: str) -> None:
    runtime = path.parent / "runtime"
    sys.path.insert(0, str(runtime / "fish-speech-1.5.0"))
    if device != "cuda":
        torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        channel.send_bytes(b"unsupported")
        return
    generator = import_module("tools.llama.generate")
    decoder = import_module("tools.vqgan.inference")
    model, step = generator.load_model(path, device, torch.bfloat16, compile=False)
    with torch.device(device):
        model.setup_caches(
            max_batch_size=FishGraph.width if mode == "batch" else 1,
            max_seq_len=FishGraph.max_prompt + MAX_TOKENS if mode == "batch" else model.config.max_seq_len,
            dtype=torch.bfloat16,
        )
    codec = decoder.load_model("firefly_gan_vq", path / "firefly-gan-vq-fsq-8x1024-21hz-generator.pth", device)
    if codec.spec_transform.sample_rate != FishSpeechTTS.sample_rate:
        raise ValueError("Unexpected Fish sample rate")
    with torch.inference_mode():
        graph = FishGraph(model, generator) if mode == "batch" else None
        channel.send_bytes(b"ready")
        while True:
            try:
                rows = json.loads(channel.recv_bytes())
            except EOFError:
                return
            if graph is None:
                _serial(channel, generator, model, step, codec, rows)
            else:
                _batch(channel, graph, codec, rows)


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as pipe:
        try:
            _run(pipe, Path(sys.argv[2]), sys.argv[3], sys.argv[4])
        except torch.cuda.OutOfMemoryError:
            pipe.send_bytes(b"oom")
