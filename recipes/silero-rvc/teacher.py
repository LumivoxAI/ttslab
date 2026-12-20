"""Whole-phrase RVC v2, adapted from Applio 3.6.5 rvc/infer/pipeline.py (LICENSE-Applio)."""

from pathlib import Path
from typing import Any

import numpy as np
import soxr
import torch
from lumivox_ttslab.silero import SileroTTS
from numpy.typing import NDArray
from scipy import signal

import _rvc_pitch

_RATE = 16_000
_FILTER = signal.butter(5, 48, btype="high", fs=_RATE)
_Wave = NDArray[np.float32]


def _source(pcm: bytes, sample_rate: int) -> _Wave:
    samples = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
    if sample_rate != _RATE:
        samples = soxr.resample(samples, sample_rate, _RATE)
    samples /= max(1.0, np.abs(samples).max() / 0.95)
    source: _Wave = signal.filtfilt(*_FILTER, samples).astype(np.float32)
    return source


def _encoder(root: Path, device: torch.device) -> Any:
    from transformers import HubertModel

    class ContentVec(HubertModel):  # type: ignore[misc]
        def __init__(self, config: Any) -> None:
            super().__init__(config)
            self.final_proj = torch.nn.Linear(config.hidden_size, config.classifier_proj_size)

    encoder, info = ContentVec.from_pretrained(
        root / "contentvec", local_files_only=True, weights_only=True, output_loading_info=True
    )
    if info["missing_keys"] or info["unexpected_keys"] or encoder.config.hidden_size != 768:
        raise ValueError("Incompatible ContentVec checkpoint")
    return encoder.eval().to(device)


def context_pcm(tts: SileroTTS) -> bytes:
    # Keep clause boundaries independent of the incremental text segmenter.
    parts = []
    size = 0
    for phrase in (
        "Сегодня днём в Москве около пяти градусов тепла,",
        "облачно, временами небольшой дождь.",
        "К вечеру похолодает до двух градусов,",
        "а ночью температура опустится до минус трёх.",
        "На дорогах возможна гололедица.",
        "Если собираешься возвращаться поздно, лучше возьми тёплую куртку.",
    ):
        part = tts._render("xenia", phrase, 60 * tts.sample_rate)
        parts.append(part)
        size += len(part)
        if size >= 8 * SileroTTS.sample_rate * 2:
            break
    return b"".join(parts)


class Engine:
    def __init__(self, root: Path, device: str) -> None:
        self.device = torch.device(device)
        self.encoder = _encoder(root, self.device)
        self.predictor = _rvc_pitch.load(root / "rmvpe/rmvpe.pt", self.device)

    def prepare_context(self, pcm: bytes, sample_rate: int) -> torch.Tensor:
        return torch.from_numpy(_source(pcm, sample_rate)[: 8 * _RATE])[None].to(self.device)
