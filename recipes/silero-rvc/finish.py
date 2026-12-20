"""Export only a full, validated W640 training run."""

import json

import torch

from paths import ROOT


def export(run):
    if run.resolve() != ROOT.resolve():
        raise ValueError("Smoke or alternate runs cannot be exported")
    checkpoint = torch.load(run / "stage2/bridge.pt", weights_only=True, map_location="cpu")
    split = json.loads((run / "split.json").read_text())
    if len(split.get("train", [])) != 22016 or len(split.get("dev", [])) != 74:
        raise ValueError("Refusing to export a reduced or incompatible split")
    if len(split.get("test", [])) != 20 or "listen" not in split:
        raise ValueError("Final reserved test/listen texts are missing")
    if checkpoint["architecture"] != {"width": 640, "attention": True}:
        raise ValueError("Unexpected final architecture")
    out = run / "final"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "bridge.tmp"
    torch.save({"architecture": checkpoint["architecture"], "weights": checkpoint["weights"]}, tmp)
    tmp.replace(out / "bridge.pt")
