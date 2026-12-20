"""Whole-phrase RVC v2, adapted from Applio 3.6.5 rvc/infer/pipeline.py (LICENSE-Applio)."""

from typing import Any
from pathlib import Path
from collections.abc import Callable

import soxr
import numpy as np
import torch
from scipy import signal
from torch.nn import functional as F
from numpy.typing import NDArray
from transformers import HubertModel

from . import _rvc_pitch, _rvc_generator
from .rvc import Precision

_RATE = 16_000
_HOP = 160
_FILTER = signal.butter(5, 48, btype="high", fs=_RATE)
_Wave = NDArray[np.float32]


def _source(pcm: bytes, sample_rate: int) -> _Wave:
    samples = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
    if sample_rate != _RATE:
        samples = soxr.resample(samples, sample_rate, _RATE)
    samples /= max(1.0, np.abs(samples).max() / 0.95)
    source: _Wave = signal.filtfilt(*_FILTER, samples).astype(np.float32)
    return source


class _ContentVec(HubertModel):  # type: ignore[misc]
    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.final_proj = torch.nn.Linear(config.hidden_size, config.classifier_proj_size)


class _Retrieval:
    def __init__(self, path: Path) -> None:
        import faiss

        self.index = faiss.read_index(str(path))
        if self.index.d != 768 or self.index.ntotal < 8 or self.index.metric_type != faiss.METRIC_L2:
            raise ValueError("Expected an RVC v2 L2 index with at least eight 768-dimensional vectors")
        self.vectors = self.index.reconstruct_n(0, self.index.ntotal)

    def blend(self, features: torch.Tensor, rate: float) -> torch.Tensor:
        distances, ids = self.index.search(features[0].cpu().numpy(), 8)
        # IVF cells can have fewer than eight entries, especially during silence.
        # FAISS pads sorted results with -1; never gather the last vector for those slots.
        if (ids[:, 0] < 0).any():
            raise ValueError("No RVC index neighbours")
        missing = ids < 0
        ids[missing] = 0
        weights = np.square(1 / np.maximum(distances, 1e-12))
        weights[missing] = 0
        weights /= weights.sum(axis=1, keepdims=True)
        retrieved = np.sum(self.vectors[ids] * weights[:, :, None], axis=1)
        return torch.from_numpy(retrieved).to(features.device) * rate + (1 - rate) * features


class Model:
    def __init__(
        self,
        path: Path,
        device: torch.device,
        pitch: int,
        index_rate: float,
        protect: float,
        rms_mix_rate: float,
        precision: Precision,
    ) -> None:
        self.generator, self.rate = _rvc_generator.load(path / "model.pth", device)
        self.retrieval = _Retrieval(path / "model.index") if index_rate else None
        self.pitch_ratio = 2 ** (pitch / 12)
        self.index_rate = index_rate
        self.protect = protect
        self.rms_mix_rate = rms_mix_rate
        self.precision = precision


def _envelope(samples: _Wave, rate: int, size: int) -> torch.Tensor:
    padded = np.pad(samples, rate // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, rate)[:: rate // 2]
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    return F.interpolate(torch.from_numpy(rms)[None, None], size=size, mode="linear")[0, 0]


def _boundaries(samples: _Wave) -> list[int]:
    # Applio searches near 38-second boundaries for a low-amplitude hop.
    if len(samples) + _HOP <= 41 * _RATE:
        return []
    sums = np.convolve(np.pad(samples, _HOP // 2, mode="reflect"), np.ones(_HOP), mode="valid")
    cuts = []
    for center in range(38 * _RATE, len(samples), 38 * _RATE):
        left = center - 6 * _RATE
        cut = left + int(np.abs(sums[left : min(center + 6 * _RATE, len(samples))]).argmin())
        if len(samples) - cut > _RATE // 20:
            cuts.append(cut // _HOP * _HOP)
    return cuts


class Engine:
    def __init__(self, root: Path, device: str) -> None:
        self.device = torch.device(device if device != "cuda" else f"cuda:{torch.cuda.current_device()}")
        encoder, info = _ContentVec.from_pretrained(
            root / "contentvec", local_files_only=True, weights_only=True, output_loading_info=True
        )
        if info["missing_keys"] or info["unexpected_keys"] or encoder.config.hidden_size != 768:
            raise ValueError("Incompatible ContentVec checkpoint")
        self.encoder = encoder.eval().to(self.device)
        self.predictor = _rvc_pitch.load(root / "rmvpe/rmvpe.pt", self.device)
        self.speaker = torch.zeros(1, device=self.device, dtype=torch.long)

    def prepare_context(self, pcm: bytes, sample_rate: int) -> torch.Tensor:
        return torch.from_numpy(_source(pcm, sample_rate)[: 8 * _RATE])[None].to(self.device)

    def warmup(self, model: Model) -> None:
        # Pay first-use CUDA costs at voice creation without consuming the caller's first noise draw.
        rng = model.generator.rng
        state = rng.get_state()
        self.convert(model, bytes(48_000), 24_000, 24_000, lambda: None)
        rng.set_state(state)

    def _render(
        self,
        model: Model,
        audio: _Wave,
        coarse: torch.Tensor,
        f0: torch.Tensor,
        check: Callable[[], None],
        context: torch.Tensor | None,
    ) -> _Wave:
        source = torch.from_numpy(audio)[None].to(self.device)
        features = self.encoder(source).last_hidden_state
        check()
        if context is not None:
            extended = torch.cat((source[:, :-_RATE], context), dim=1)
            contextual = self.encoder(extended).last_hidden_state
            check()
            # ContentVec centers: 200 + 320*i. Keep both local margins for the generator.
            first = _RATE // 320
            stop = (len(audio) - _RATE - 200 + 319) // 320
            features[:, first:stop] = contextual[:, first:stop]
            del contextual, extended
        original = features
        if model.retrieval is not None:
            features = model.retrieval.blend(features, model.index_rate)
            check()
        features = features.repeat_interleave(2, dim=1)
        length = features.shape[1]
        f0 = f0[:, :length]
        if model.retrieval is not None and model.protect < 0.5:
            weight = torch.where(f0 < 1, model.protect, 1.0).unsqueeze(-1)
            features = features * weight + original.repeat_interleave(2, dim=1) * (1 - weight)
        lengths = torch.tensor([length], device=self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=model.precision is Precision.AMP_FP16):
            waveform = model.generator.infer(features, lengths, coarse[:, :length], f0, self.speaker)
        # Drop the reflected second on each side, not real leading/trailing silence.
        result: _Wave = waveform[0, 0, model.rate : -model.rate].float().cpu().numpy()
        check()
        return result

    def convert(
        self,
        model: Model,
        pcm: bytes,
        sample_rate: int,
        output_rate: int,
        check: Callable[[], None],
        context: torch.Tensor | None = None,
    ) -> bytes:
        source = _source(pcm, sample_rate)
        padded = np.pad(source, _RATE, mode="reflect")
        check()
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            pitch = self.predictor.infer_from_audio(padded, thred=0.03)[: len(padded) // _HOP]
            check()
            pitch *= model.pitch_ratio
            mel = 1127 * np.log1p(pitch / 700)
            low, high = 1127 * np.log1p(np.array([50, 1100]) / 700)
            bins = np.rint(np.clip((mel - low) * 254 / (high - low) + 1, 1, 255))
            coarse = torch.as_tensor(bins, dtype=torch.long, device=self.device)[None]
            f0 = torch.as_tensor(pitch, dtype=torch.float32, device=self.device)[None]
            parts = []
            start = 0
            for end in [*_boundaries(source), len(source)]:
                extra = _HOP if end < len(source) else 0
                clip = padded[start : end + 2 * _RATE + extra]
                offset = start // _HOP
                parts.append(self._render(model, clip, coarse[:, offset:], f0[:, offset:], check, context))
                start = end
        result = np.concatenate(parts) if len(parts) > 1 else parts[0]
        if model.rms_mix_rate != 1:
            src = _envelope(source, _RATE, len(result))
            dst = _envelope(result, model.rate, len(result)).clamp_min_(1e-6)
            result *= (src / dst).pow_(1 - model.rms_mix_rate).numpy()
        peak = np.abs(result).max()
        if not np.isfinite(peak):
            raise ValueError("Non-finite RVC output")
        if peak > 0.99:
            result /= peak / 0.99
        if model.rate != output_rate:
            result = soxr.resample(result, model.rate, output_rate)
        return np.clip(np.rint(result * 32768), -32768, 32767).astype("<i2").tobytes()
