"""Whole-phrase RVC v2, adapted from Applio 3.6.5 rvc/infer/pipeline.py (LICENSE-Applio)."""

import math
from pathlib import Path
from collections.abc import Callable

import soxr
import numpy as np
import torch
from numpy.typing import NDArray

from . import _rvc_bridge, _rvc_generator
from .rvc import Precision

_Wave = NDArray[np.float32]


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
        precision: Precision,
    ) -> None:
        self.generator, self.rate = _rvc_generator.load(path / "model.pth", device)
        self.retrieval = _Retrieval(path / "model.index") if index_rate else None
        self.pitch_ratio = 2 ** (pitch / 12)
        self.index_rate = index_rate
        self.protect = protect
        self.precision = precision


class Engine:
    def __init__(self, root: Path, device: str) -> None:
        self.device = torch.device(device if device != "cuda" else f"cuda:{torch.cuda.current_device()}")
        self.bridge = _rvc_bridge.load(root / "bridge/model.safetensors", self.device)
        self.speaker = torch.zeros(1, device=self.device, dtype=torch.long)

    def warmup(self, model: Model) -> None:
        # Pay first-use CUDA costs at voice creation without consuming the caller's first noise draw.
        rng = model.generator.rng
        state = rng.get_state()
        try:
            self.synthesize(model, torch.zeros((80, 192), device=self.device), lambda: None)
        finally:
            rng.set_state(state)

    def synthesize(self, model: Model, states: torch.Tensor, check: Callable[[], None]) -> bytes:
        if not 0 < len(states) < 41 * 80:
            raise ValueError("Bridge requires a nonempty segment shorter than 41 seconds")
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            features, hz = self.bridge.predict(states)
            check()
            return self.decode(model, features, hz, check)

    def decode(self, model: Model, features: torch.Tensor, hz: torch.Tensor, check: Callable[[], None]) -> bytes:
        if model.pitch_ratio != 1:
            hz *= model.pitch_ratio
        low, high = math.log1p(50 / 700), math.log1p(1100 / 700)
        coarse = ((torch.log1p(hz / 700) - low) * (254 / (high - low)) + 1).round().clamp_(1, 255).long()
        return _pcm(self._decode(model, features, coarse, hz, check), model.rate, 24000)

    def _decode(
        self,
        model: Model,
        features: torch.Tensor,
        coarse: torch.Tensor,
        f0: torch.Tensor,
        check: Callable[[], None],
    ) -> _Wave:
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
        lengths = torch.full((1,), length, device=self.device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.float16, enabled=model.precision is Precision.AMP_FP16):
            waveform = model.generator.infer(features, lengths, coarse[:, :length], f0, self.speaker)
        # Drop the reflected second on each side, not real leading/trailing silence.
        result: _Wave = waveform[0, 0, model.rate : -model.rate].float().cpu().numpy()
        check()
        return result


def _pcm(result: _Wave, rate: int, output_rate: int) -> bytes:
    peak = np.abs(result).max()
    if not np.isfinite(peak):
        raise ValueError("Non-finite RVC output")
    if peak > 0.99:
        result /= peak / 0.99
    if rate != output_rate:
        result = soxr.resample(result, rate, output_rate)
    return np.clip(np.rint(result * 32768), -32768, 32767).astype("<i2").tobytes()
