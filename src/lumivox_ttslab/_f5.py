"""Single-utterance inference adapted from SWivid/F5-TTS 229a5b709a5f296382b339785a6b0b1b7362ee91.

MIT License
Copyright (c) 2024 Yushen CHEN

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math
from pathlib import Path
from threading import Event
from concurrent.futures import CancelledError

import torch
import soundfile as sf
import torch.nn.functional as F
from torch import Tensor
from vocos import Vocos
from torchaudio.functional import resample

from .f5 import _HOP, F5TTS, F5Generation, _frames

_RATE = F5TTS.sample_rate
# Empirically pruned low-NFE schedules, expressed in 32nds before sway sampling.
_EPSS = {
    5: (0, 2, 4, 8, 16, 32),
    6: (0, 2, 4, 6, 8, 16, 32),
    7: (0, 2, 4, 6, 8, 16, 24, 32),
    10: (0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32),
    12: (0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32),
    16: (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32),
}


def _reference(path: Path) -> tuple[Tensor, float]:
    with sf.SoundFile(path) as source:
        rate = source.samplerate
        if source.channels != 1 or not 0 < source.frames <= 12 * rate:
            raise ValueError("Expected a nonempty mono reference of at most 12 seconds")
        audio = torch.from_numpy(source.read(dtype="float32"))
    if rate != _RATE:
        audio = resample(audio, rate, _RATE)
    if audio.numel() <= 512:
        raise ValueError("Reference too short for the mel window")
    rms = float(audio.square().mean().sqrt())
    if not math.isfinite(rms) or rms == 0:
        raise ValueError("Reference must contain finite, non-silent audio")
    gain = max(1.0, 0.1 / rms)
    return audio.mul_(gain).unsqueeze(0), gain


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    pairs = x.unflatten(-1, (32, 2))
    other = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    return (x * cos + other * sin).half()


def _modulate(x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
    return F.layer_norm(x, (1024,), eps=1e-6) * (1 + scale) + shift


class Engine:
    """Shared SFT-256K and RL-V2 geometry. Load EMA tensors without training modules."""

    def __init__(self, checkpoint: Path, vocab: Path, config: Path, decoder: Path, device: str) -> None:
        self.device = torch.device(device if device != "cuda" else f"cuda:{torch.cuda.current_device()}")
        self.tokens = {c: i for i, c in enumerate(vocab.read_text(encoding="utf-8").splitlines(), 1)}
        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)["ema_model_state_dict"]
        prefix = "ema_model.transformer."
        self.freq = state.pop(prefix + "rotary_embed.inv_freq").to(self.device, torch.float32)
        self.w = {
            key.removeprefix(prefix): value.to(self.device, torch.float16)
            for key, value in state.items()
            if key.startswith(prefix)
        }
        if self.w["text_embed.text_embed.weight"].shape != (len(self.tokens) + 1, 512):
            raise ValueError("Incompatible ESpeech vocabulary")
        # Pack the three projections once for a single matrix multiply per attention block.
        self.blocks = tuple(f"transformer_blocks.{i}." for i in range(22))
        for block in self.blocks:
            for suffix in (".weight", ".bias"):
                self.w[block + "qkv" + suffix] = torch.cat(
                    [self.w.pop(block + "attn.to_" + name + suffix) for name in "qkv"]
                )
        with torch.random.fork_rng(devices=[]):
            self.vocos = Vocos.from_hparams(str(config))
        self.vocos.load_state_dict(torch.load(decoder, map_location="cpu", weights_only=True))
        self.vocos.eval().to(self.device)

    def _linear(self, x: Tensor, name: str) -> Tensor:
        return F.linear(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def _conv(self, x: Tensor, name: str, groups: int) -> Tensor:
        return F.conv1d(x, self.w[name + ".weight"], self.w[name + ".bias"], padding="same", groups=groups)

    def _text(self, text: str, frames: int) -> Tensor:
        # The unconditional branch drops tokens but retains the original padding mask.
        ids = torch.tensor([self.tokens.get(c, 1) for c in text], device=self.device)
        ids = F.pad(ids, (0, frames - len(text)))
        mask = (ids == 0)[:, None]
        x = F.embedding(torch.stack((ids, torch.zeros_like(ids))), self.w["text_embed.text_embed.weight"])
        phase = torch.outer(
            torch.arange(frames, device=self.device), 10000 ** (-torch.arange(256, device=self.device) / 256)
        )
        x += torch.cat((phase.cos(), phase.sin()), dim=-1).half()
        x.masked_fill_(mask, 0)
        for i in range(4):
            p = f"text_embed.text_blocks.{i}."
            y = self._conv(x.transpose(1, 2), p + "dwconv", 512).transpose(1, 2)
            y = F.layer_norm(y, (512,), self.w[p + "norm.weight"], self.w[p + "norm.bias"], 1e-6)
            y = F.gelu(self._linear(y, p + "pwconv1"))
            norm = y.norm(dim=1, keepdim=True)
            y = (
                self.w[p + "grn.gamma"] * (y * (norm / (norm.mean(-1, keepdim=True) + 1e-6)))
                + self.w[p + "grn.beta"]
                + y
            )
            x.add_(self._linear(y, p + "pwconv2")).masked_fill_(mask, 0)
        return x

    def _schedule(self, steps: int) -> tuple[Tensor, Tensor]:
        t = (
            torch.tensor(_EPSS[steps], device=self.device) / 32
            if steps in _EPSS
            else torch.linspace(0, 1, steps + 1, device=self.device)
        )
        t = 1 - torch.cos(t * (math.pi / 2))
        frequencies = torch.exp(torch.arange(128, device=self.device) * (-math.log(10000) / 127))
        phase = torch.outer(t[:-1] * 1000, frequencies)
        emb = self._linear(torch.cat((phase.sin(), phase.cos()), dim=-1).half(), "time_embed.time_mlp.0")
        return F.silu(self._linear(F.silu(emb), "time_embed.time_mlp.2")), t.diff()

    def _flow(self, noise: Tensor, context: Tensor, time: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = self._linear(torch.cat((noise.expand(2, -1, -1), context), dim=-1), "input_embed.proj")
        pos = x.transpose(1, 2)
        for i in (0, 2):
            pos = F.mish(self._conv(pos, f"input_embed.conv_pos_embed.conv1d.{i}", 16))
        x += pos.transpose(1, 2)
        for p in self.blocks:
            shift, scale, gate, ff_shift, ff_scale, ff_gate = self._linear(time, p + "attn_norm.linear").chunk(6)
            qkv = self._linear(_modulate(x, scale, shift), p + "qkv")
            q, k, v = qkv.view(2, -1, 3, 16, 64).permute(2, 0, 3, 1, 4).unbind()
            attn = F.scaled_dot_product_attention(_rotate(q, cos, sin), _rotate(k, cos, sin), v)
            x += gate * self._linear(attn.transpose(1, 2).flatten(2), p + "attn.to_out.0")
            y = self._linear(_modulate(x, ff_scale, ff_shift), p + "ff.ff.0.0")
            x += ff_gate * self._linear(F.gelu(y, approximate="tanh"), p + "ff.ff.2")
        scale, shift = self._linear(time, "norm_out.linear").chunk(2)
        pred, null = self._linear(_modulate(x, scale, shift), "proj_out").unbind()
        return pred + 2 * (pred - null)

    def render(
        self,
        text: str,
        reference: Path | tuple[Tensor, float],
        transcript: str,
        generation: F5Generation,
        cancel: Event | None,
    ) -> bytes:
        with torch.inference_mode():
            audio, gain = _reference(reference) if isinstance(reference, Path) else reference
            start = audio.shape[-1] // _HOP
            frames = _frames(start, transcript, text, generation.speed)
            if not 1 <= len(text) <= 600:
                raise ValueError("Expected 1–600 characters")
            if frames * _HOP > 30 * _RATE:
                raise ValueError("Estimated duration exceeds 30 seconds including reference; shorten the phrase")
            mel = self.vocos.feature_extractor.mel_spec(audio.to(self.device)).clamp_min_(1e-5).log_()
            cond = F.pad(mel.transpose(1, 2).half(), (0, 0, 0, frames - mel.shape[-1]))
            context = torch.cat(
                (torch.cat((cond, torch.zeros_like(cond))), self._text(transcript + text, frames)), dim=-1
            )
            phase = torch.outer(torch.arange(frames, device=self.device), self.freq).repeat_interleave(2, dim=-1)
            cos, sin = phase.cos(), phase.sin()
            times, deltas = self._schedule(generation.steps)
            rng = torch.Generator(device=self.device).manual_seed(generation.seed)
            noise = torch.randn((frames, 100), generator=rng, device=self.device, dtype=torch.float16)
            for time, dt in zip(times, deltas, strict=True):
                if cancel is not None and cancel.is_set():
                    raise CancelledError
                noise += dt * self._flow(noise, context, time, cos, sin)
            wave = self.vocos.decode(noise[start:].T.unsqueeze(0).float())
            if not torch.isfinite(wave).all():
                raise RuntimeError("Non-finite F5 waveform")
            pcm = wave.mul_(32768 / gain).round_().clamp_(-32768, 32767).short().cpu()
            if cancel is not None and cancel.is_set():
                raise CancelledError
            result: bytes = pcm.numpy().tobytes()
            return result
