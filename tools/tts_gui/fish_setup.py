"""Explicitly provision Fish Speech 1.5 for the local listening GUI only."""

import sys
import shutil
import hashlib
import tarfile
import argparse
import tempfile
import subprocess
from pathlib import Path
from urllib.request import urlopen

_SOURCE = "https://codeload.github.com/fishaudio/fish-speech/tar.gz/refs/tags/v1.5.0"
_HUB = "https://huggingface.co/fishaudio/fish-speech-1.5/resolve/275a984d33c33659e39eed41ff5bcd6e67517f4c/"
_FILES = {
    "model.pth": "918dc960372cc1b77bbafb14c48ef7a1634ecf75d4eb85b78607223b780d6001",
    "firefly-gan-vq-fsq-8x1024-21hz-generator.pth": "01b81dbf753224a156c3fe139b88bf0b9a0f54b11bee864f95e66511c3ccd754",
    "config.json": "a664db2371b8d3eb1e8caba60b3c4e13c6b82f1192df3f7fa8089141124e521b",
    "special_tokens.json": "4f6b025025ef68186422ce5646a4a7c1bf34f22a61c5bf78c5d501e425932dc4",
    "tokenizer.tiktoken": "065011318f0534795a6479fb9640d05ae308eae6a4b590c7c48f71e472bc8dbc",
}
# The GUI environment supplies Torch, torchaudio, Transformers and their dependencies.
_OVERLAY = (
    "antlr4-python3-runtime==4.9.3",
    "einx==0.3.0",
    "frozendict==2.5.1",
    "hydra-core==1.3.2",
    "lightning==2.6.6",
    "lightning-utilities==0.15.3",
    "loguru==0.8.0",
    "loralib==0.1.2",
    "natsort==8.4.0",
    "omegaconf==2.3.0",
    "pytorch-lightning==2.6.6",
    "torchmetrics==1.9.0",
    "vector-quantize-pytorch==1.14.24",
    "tiktoken==0.14.0",
)


def _verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path.name}")


def _fetch(url: str, dest: Path, expected: str) -> None:
    if dest.exists():
        _verify(dest, expected)
        return
    print(f"Downloading {dest.name}", flush=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / dest.name
        with urlopen(url, timeout=90) as response, path.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        _verify(path, expected)
        path.rename(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2].parent / "data")
    root = parser.parse_args().data.expanduser().resolve() / "model/fish-speech"
    weights = root / "fish-speech-1.5"
    weights.mkdir(parents=True, exist_ok=True)
    print("Fish Audio Fish Speech 1.5 · CC BY-NC-SA 4.0 · local noncommercial listening only")
    for name, digest in _FILES.items():
        _fetch(_HUB + name, weights / name, digest)
    runtime = root / "runtime"
    runtime.mkdir(exist_ok=True)
    archive = runtime / "v1.5.0.tar.gz"
    _fetch(_SOURCE, archive, "3fa944fc160a89875343d904506d4b51f6b75bbd64e4f43923e1ada19c9df05c")
    with tarfile.open(archive) as source:
        source.extractall(runtime, filter="data")
    subprocess.run(
        ["uv", "pip", "install", "--python", sys.executable, "--target", str(runtime / "deps"), "--no-deps", *_OVERLAY],
        check=True,
    )


if __name__ == "__main__":
    main()
