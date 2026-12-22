"""Fetch only pinned assets. Never write into a shared model directory."""

import hashlib
import shutil
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from paths import DATA, SHARED

CONTENT = "https://huggingface.co/IAHispano/Applio/resolve/fa013c74c160d5d9964da9b128b0485f3312a105/Resources/embedders/contentvec/"
ASSETS = {
    "silero-tts/v5_6_ru.pt": (
        "https://models.silero.ai/models/tts/ru/v5_6_ru.pt",
        "04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e",
    ),
    "rvc/contentvec/config.json": (
        CONTENT + "config.json",
        "2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b",
    ),
    "rvc/contentvec/pytorch_model.bin": (
        CONTENT + "pytorch_model.bin",
        "d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e",
    ),
    "rvc/rmvpe/rmvpe.pt": (
        "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/rmvpe.pt",
        "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193",
    ),
    "rvc/voices/masha/model.pth": (
        "https://github.com/Friskes/voice-changer/releases/download/v1.0.0/ru-masha-200.zip",
        "58d325a46047efc763034bf36c96dbc77db0ea33fb4ac0375b2c77de093e1c57",
    ),
    "rvc/voices/elena/model.pth": (
        "https://huggingface.co/niobures/RVC-Models/resolve/4d174cf0b72edfcdba74c8510bdc894a2dd53b3c/rvc-big-ru-voice-pack/%D0%90%D0%BA%D1%82%D1%80%D0%B8%D1%81%D1%8B%20%D0%B4%D1%83%D0%B1%D0%BB%D0%B5%D0%B6%D0%B0/%D0%95%D0%BB%D0%B5%D0%BD%D0%B0%20%D0%A8%D1%83%D0%BB%D1%8C%D0%BC%D0%B0%D0%BD/Shulman_Elena.pth",
        "9f7077d8cdf0f657c334f2cf7f4b23ba591abf47d1615166f2dc436a2b9f6e4e",
    ),
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(name, url, expected):
    target = DATA / "model" / name
    if target.is_file() and digest(target) == expected:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    source = SHARED / "model" / name
    with TemporaryDirectory(dir=target.parent) as tmp:
        part = Path(tmp) / "download"
        if source.is_file() and digest(source) == expected:
            shutil.copyfile(source, part)
        else:
            print("Downloading", name, flush=True)
            with urlopen(url, timeout=120) as response, part.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024**2)
            if url.endswith(".zip"):
                if digest(part) != "fbb2182d0ddd078ec960edf346d6d88b5be10b7d7d5f8603cbb38d16f250181a":
                    raise ValueError("Masha archive SHA-256 mismatch")
                with zipfile.ZipFile(part) as archive:
                    (member,) = [p for p in archive.namelist() if Path(p).name == "ru-masha_200e_30600s.pth"]
                    part = Path(tmp) / "model.pth"
                    with archive.open(member) as src, part.open("wb") as out:
                        shutil.copyfileobj(src, out)
        if digest(part) != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        part.replace(target)


if __name__ == "__main__":
    if DATA.resolve() != DATA:
        raise ValueError(f"Refusing a redirected training tree: {DATA}")
    marker = DATA / ".recipe"
    if DATA.exists() and not marker.is_file():
        raise ValueError(f"Not a recipe-owned tree: {DATA}")
    if sys.argv[1:] == ["clean"]:
        if DATA.exists():
            shutil.rmtree(DATA)
    elif sys.argv[1:] == ["setup"]:
        DATA.mkdir(parents=True, exist_ok=True)
        marker.touch()
        for name, spec in ASSETS.items():
            fetch(name, *spec)
    else:
        raise SystemExit("assets.py setup|clean")
