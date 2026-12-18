"""Inference-only RMVPE pitch extraction."""

from pathlib import Path

import torch

from ._model import RMVPE


def load(path: Path, device: torch.device) -> RMVPE:
    """Load a local RMVPE checkpoint for inference on ``device``."""
    model = RMVPE()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.model.load_state_dict(checkpoint, strict=True)
    model.to(device).eval()
    return model


__all__ = ["RMVPE", "load"]
