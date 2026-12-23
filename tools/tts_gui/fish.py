"""Resident, checkout-only Fish 1.5 worker. Never import upstream's `tools` in the GUI."""

from __future__ import annotations

import os
import sys
import json
import random
import socket
import subprocess
from pathlib import Path
from importlib import import_module
from dataclasses import asdict, dataclass
from multiprocessing.connection import Connection

MAX_TOKENS = 1024


@dataclass(frozen=True, slots=True)
class FishGeneration:
    seed: int = 42
    temperature: float = 0.6
    top_p: float = 0.9
    repetition_penalty: float = 1.2

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Fish: seed должен быть целым числом от 0 до 4294967295")
        for name, value in (("temperature", self.temperature), ("repetition_penalty", self.repetition_penalty)):
            if type(value) not in (int, float) or not 0 < value < 2:
                raise ValueError(f"Fish: {name} должен быть больше 0 и меньше 2")
        if type(self.top_p) not in (int, float) or not 0 < self.top_p <= 1:
            raise ValueError("Fish: top_p должен быть больше 0 и не больше 1")


class FishError(RuntimeError):
    """Safe user-facing error, never populated from worker exception text."""


class FishSpeech:
    sample_rate = 44100

    def __init__(self, model_path: Path, device: str) -> None:
        runtime = model_path.parent / "runtime"
        if not (runtime / "deps").is_dir() or not (model_path / "model.pth").is_file():
            raise FishError("Установите локальную модель Fish Speech 1.5: just fish-setup")
        parent, child = socket.socketpair()
        with parent, child:
            self._process = subprocess.Popen(
                [sys.executable, "-I", __file__, str(child.fileno()), str(model_path), device],
                pass_fds=(child.fileno(),),
                start_new_session=True,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "TQDM_DISABLE": "1"},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._channel = Connection(parent.detach())
        try:
            if self._receive() != b"ready":
                raise FishError("Проверьте установку Fish Speech 1.5 и поддержку BF16 на GPU.")
        except BaseException:
            self.close()
            raise

    def _receive(self) -> bytes:
        if not self._channel.poll(180):
            raise TimeoutError("Fish Speech timed out")
        reply = self._channel.recv_bytes()
        if reply == b"oom":
            raise MemoryError
        return reply

    def synthesize(self, text: str, generation: FishGeneration) -> bytes:
        self._channel.send_bytes(json.dumps([text, asdict(generation)]).encode())
        audio = self._receive()
        if audio == b"limit":
            raise FishError("Достигнут лимит Fish Speech (около 47 с). Сократите текст или смените seed.")
        if not audio:
            raise FishError("Fish Speech не вернул аудио. Измените текст или seed.")
        return audio

    def close(self) -> None:
        self._channel.close()
        self._process.terminate()
        self._process.wait()


def _worker(channel: Connection, model_path: Path, device: str) -> None:
    runtime = model_path.parent / "runtime"
    sys.path[:0] = [str(runtime / "deps"), str(runtime / "fish-speech-1.5.0")]
    import numpy as np
    import torch

    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        channel.send_bytes(b"unsupported")
        return
    generator = import_module("tools.llama.generate")
    decoder = import_module("tools.vqgan.inference")
    try:
        model, step = generator.load_model(model_path, device, torch.bfloat16, compile=False)
        with torch.device(device):
            model.setup_caches(max_batch_size=1, max_seq_len=model.config.max_seq_len, dtype=torch.bfloat16)
        codec = decoder.load_model(
            "firefly_gan_vq", model_path / "firefly-gan-vq-fsq-8x1024-21hz-generator.pth", device
        )
        if codec.spec_transform.sample_rate != FishSpeech.sample_rate:
            raise ValueError("Unexpected Fish sample rate")
        channel.send_bytes(b"ready")
        while True:
            try:
                text, options = json.loads(channel.recv_bytes())
            except EOFError:
                return
            seed = options.pop("seed")
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            with torch.inference_mode():
                # None/None skips even the system message. Empty lists match the no-reference CLI.
                sample, end = generator.generate_long(
                    model=model,
                    device=device,
                    decode_one_token=step,
                    text=text,
                    prompt_text=[],
                    prompt_tokens=[],
                    iterative_prompt=False,
                    max_new_tokens=MAX_TOKENS,
                    **options,
                )
                if sample.action != "sample" or end.action != "next":
                    raise RuntimeError("Unexpected Fish response")
                frames = sample.codes.shape[1]
                if frames >= MAX_TOKENS - 1:
                    channel.send_bytes(b"limit")
                    continue
                if not frames:
                    channel.send_bytes(b"")
                    continue
                audio, _ = codec.decode(
                    indices=sample.codes[None], feature_lengths=torch.tensor([frames], device=device)
                )
                pcm = audio[0, 0].float().cpu().numpy()
                if not np.isfinite(pcm).all():
                    channel.send_bytes(b"")
                    continue
                channel.send_bytes(np.rint(pcm * 32768).clip(-32768, 32767).astype("<i2").tobytes())
    except torch.cuda.OutOfMemoryError:
        channel.send_bytes(b"oom")


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as pipe:
        _worker(pipe, Path(sys.argv[2]), sys.argv[3])
