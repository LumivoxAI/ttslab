"""Optional Russian stress and ё restoration from local RUAccent Small weights."""

import re
from pathlib import Path
from threading import Lock
from contextlib import suppress
from dataclasses import dataclass
from collections.abc import Callable

from lumivox_core.logger import Logger

from .normalization import NormalizedText

_ACUTE = re.compile(r"\+?([аеёиоуыэюя])\u0301", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class AccentedText:
    """Keep the written input separate from the pronunciation with + before stressed vowels."""

    original: str
    marked: str


class RussianAccent:
    """Load once and serialize calls to the CPU model and its word cache."""

    def __init__(self, path: str | Path, *, threads: int = 4, logger: Logger | None = None) -> None:
        ready = False
        try:
            if threads < 1:
                raise ValueError("threads must be positive")
            root = Path(path).resolve(strict=True)
            # RUAccent 2.0.0 falls back to Hub downloads if homograph_small is absent.
            for file in (
                "homograph_small/ctx_multi.onnx",
                "homograph_small/majority.json",
                "homograph_small/morph_pick.json.gz",
                "homograph_small/morphdict.json.gz",
                "stress_small/model.onnx",
                "stress_patch.json.gz",
            ):
                if not (root / file).is_file():
                    raise FileNotFoundError(root / file)
            from ruaccent import RUAccent

            model = RUAccent().load(model="small", workdir=root, threads=threads)
            self._predict: Callable[[str], str] = model.process_all
            self._lock = Lock()
            ready = True
        finally:
            if logger is not None:
                with suppress(Exception):
                    logger.info("russian_accent_initialized", success=ready)

    def prepare(self, text: str | NormalizedText) -> AccentedText:
        """Preserve the written original and render manual + or acute stress as +."""
        if isinstance(text, NormalizedText):
            original, source = text.original, text.normalized
        else:
            original = source = text
        if "\u0301" in source:
            source = _ACUTE.sub(r"+\1", source)
        with self._lock:
            return AccentedText(original, self._predict(source))
