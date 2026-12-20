"""Package the evaluated W640 without replacing an installed voice or bridge."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from assets import digest
from paths import ROOT, SHARED


def package(checkpoint, dest):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["architecture"] != {"width": 640, "attention": True}:
        raise ValueError("Expected W640 attention checkpoint")
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "model.safetensors"
    save_file(state["weights"], path)
    path.with_suffix(".sha256").write_text(digest(path) + "\n")


def export():
    source = ROOT / "review/bridge"
    checksum = (source / "model.sha256").read_text().strip()
    if digest(source / "model.safetensors") != checksum:
        raise ValueError("Evaluated weights changed")
    if digest(ROOT / "final/bridge.pt") != (ROOT / "review/checkpoint.sha256").read_text().strip():
        raise ValueError("Checkpoint changed since evaluation")
    target = SHARED / "model/rvc/bridge"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if (
            digest(target / "model.safetensors") != checksum
            or (target / "model.sha256").read_text().strip() != checksum
        ):
            raise FileExistsError(f"Move the existing deployment aside before installing: {target}")
    else:
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / "bridge"
            shutil.copytree(source, staged)
            staged.rename(target)
    print(checksum, target)


if __name__ == "__main__":
    export()
