"""Measure warm, serial text-to-PCM requests in a fresh process. JSON on stdout."""

import os
import json
import math
import shutil
import argparse
import platform
import subprocess
from time import perf_counter
from typing import Protocol
from pathlib import Path
from statistics import median
from collections.abc import Iterator

import torch

from lumivox_ttslab.silero import SileroTTS

DATA = Path(__file__).resolve().parents[2] / "data"
FORECAST = (
    "Сегодня будет прохладно и пасмурно.",
    "После обеда начнётся небольшой дождь, а ближе к вечеру усилится ветер.",
    "Если собираешься на прогулку, захвати зонт и лёгкую куртку.",
)
PLAN = (
    "До следующей встречи осталось около часа.",
    "Сначала я бы ответил на срочные письма и проверил документы, которые прислали вчера вечером.",
    "Потом можно спокойно подготовиться к разговору и выписать вопросы, которые нужно обсудить с командой.",
    "Если хочешь, я напомню тебе о встрече за десять минут до начала и открою нужные материалы.",
)
CASES = {
    "confirm": ("Готово.",),
    "reminder": ("Я напомню тебе завтра утром позвонить в поликлинику и записаться на приём к врачу.",),
    "forecast": (" ".join(FORECAST),),
    "forecast_sentences": FORECAST,
    "plan": (" ".join(PLAN),),
    "plan_sentences": PLAN,
    "english": (
        "Your train leaves tomorrow morning. I suggest leaving the house a little earlier than usual, "
        "because there is road work near the station and traffic may be slow.",
    ),
    "mixed": ("В календаре встреча с названием Project Review. Она начнётся через полчаса.",),
}


class Synthesizer(Protocol):
    @property
    def sample_rate(self) -> int: ...

    def synthesize(self, text: str) -> Iterator[bytes]: ...


def measure(tts: Synthesizer, parts: tuple[str, ...]) -> dict[str, float]:
    size = 0
    first = None
    start = perf_counter()
    for text in parts:
        for pcm in tts.synthesize(text):
            if first is None and pcm:
                first = perf_counter()
            size += len(pcm)
    end = perf_counter()
    if first is None:
        raise ValueError("no playable PCM")
    seconds = size / (2 * tts.sample_rate)
    return {
        "first_ms": (first - start) * 1000,
        "total_ms": (end - start) * 1000,
        "audio_s": seconds,
        "rtf": (end - start) / seconds,
    }


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    result = {}
    for key in rows[0]:
        values = sorted(row[key] for row in rows)
        result[f"{key}_p50"] = median(values)
        result[f"{key}_p95"] = values[math.ceil(0.95 * len(values)) - 1]
    result["realtime_x"] = 1 / result["rtf_p50"]
    return result


def process_mib() -> int | None:
    # Snapshot across this PID's GPUs, including context and non-Torch allocations.
    if not shutil.which("nvidia-smi"):
        return None
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    sizes = []
    for row in result.stdout.splitlines():
        pid, _, size = row.partition(",")
        if pid.strip() == str(os.getpid()) and size.strip().isdigit():
            sizes.append(int(size))
    return sum(sizes) if sizes else None


def memory(device: str) -> dict[str, float | None]:
    if device == "cpu":
        return {}
    torch.cuda.synchronize(device)
    return {
        "allocated": torch.cuda.memory_allocated(device) / 2**20,
        "reserved": torch.cuda.memory_reserved(device) / 2**20,
        "process": process_mib(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error("repeats and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    device = args.device
    gpu = device != "cpu"
    root = args.data / "model" / "silero-tts"
    english = root / "v3_en.pt"
    if not english.is_file():
        parser.error("benchmark requires v3_en.pt as well as v5_6_ru.pt")
    start = perf_counter()
    with SileroTTS(root / "v5_6_ru.pt", english_path=english, device=device) as tts:
        if gpu:
            torch.cuda.synchronize(device)
        setup_ms = (perf_counter() - start) * 1000
        ready = memory(device)
        # Keep shape-specific first calls visible but out of the steady-state distribution.
        first_pass = {name: measure(tts, parts) for name, parts in CASES.items()}
        warm = memory(device)
        if gpu:
            torch.cuda.reset_peak_memory_stats(device)
        samples: dict[str, list[dict[str, float]]] = {name: [] for name in CASES}
        for _ in range(args.repeats):
            for name, parts in CASES.items():
                samples[name].append(measure(tts, parts))
        peak = {}
        if gpu:
            torch.cuda.synchronize(device)
            peak = {
                "allocated": torch.cuda.max_memory_allocated(device) / 2**20,
                "reserved": torch.cuda.max_memory_reserved(device) / 2**20,
            }
    closed = memory(device)
    if gpu:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    report = {
        "backend": "silero v5_6_ru/xenia + v3_en/en_0",
        "sample_rate": tts.sample_rate,
        "device": device,
        "gpu": torch.cuda.get_device_name(device) if gpu else None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "threads": args.threads,
        "repeats": args.repeats,
        "setup_ms": setup_ms,
        "memory_mib": {"ready": ready, "warm": warm, "peak": peak, "closed": closed, "cleared": memory(device)},
        "cases": CASES,
        "first_pass": first_pass,
        "summary": {name: summarize(rows) for name, rows in samples.items()},
        "samples": samples,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
