"""Backend-specific readings. Configuration holds no models or mutable caches."""

import re
from typing import Self, Unpack, Literal, TypedDict
from pathlib import Path
from dataclasses import field, replace, dataclass

from .accent import _ACUTE, RussianAccent
from .normalization import NormalizedText

type Stress = Literal["auto", "none", "ruaccent"]
type Backend = Literal["silero", "f5", "qwen"]


@dataclass(frozen=True, slots=True)
class PronunciationRule:
    """A whole word/phrase or a trusted Python regex with a Match.expand template."""

    pattern: str
    replacement: str
    regex: bool = False


class _Changes(TypedDict, total=False):
    stress: Stress
    rules: bool
    user: tuple[PronunciationRule, ...]
    domain: tuple[PronunciationRule, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class RussianPronunciation:
    """Selective rules are independent of automatic prediction and normalization."""

    stress: Stress = "auto"
    rules: bool = True
    user: tuple[PronunciationRule, ...] = ()
    domain: tuple[PronunciationRule, ...] = ()

    def __post_init__(self) -> None:
        if self.stress not in ("auto", "none", "ruaccent") or type(self.rules) is not bool:
            raise ValueError("Invalid stress mode or rules switch")
        for tier in (self.user, self.domain):
            if not isinstance(tier, tuple) or not all(isinstance(rule, PronunciationRule) for rule in tier):
                raise TypeError("Expected a tuple of PronunciationRule objects")

    @classmethod
    def silero(cls) -> Self:
        return cls()

    @classmethod
    def f5(cls) -> Self:
        return cls(stress="ruaccent")

    @classmethod
    def qwen(cls) -> Self:
        return cls(rules=False)

    def set(self, **changes: Unpack[_Changes]) -> Self:
        return replace(self, **changes)


@dataclass(frozen=True, slots=True)
class Reading:
    """Private speech data, prepared once for one adapter. Never log this payload."""

    original: str = field(repr=False)
    text: str = field(repr=False)
    corrections: tuple[tuple[str, str], ...] = field(repr=False)
    _owner: object = field(repr=False, compare=False)


_QWEN_MARK = re.compile(r"(?<!\+)\+([аеёиоуыэюя])\u0301?", re.I)
_MARK = re.compile(r"\+(?=[аеёиоуыэюя])", re.I)
_WORD = re.compile(r"[а-яё+]+", re.I)
_LEFT = r"(?<![\w+́-])"
_RIGHT = r"(?![\w+́-])"
_SYSTEM = (
    PronunciationRule(r"(сколько\s+и\s+)все(?=\s*(?:[.!?…—–]|\Z))", r"\g<1>вс+е", True),
    PronunciationRule(r"(всё\s+)равно", r"\g<1>равн+о", True),
)


def _marked(source: str, replacement: str) -> str:
    """Only add pronunciation marks. Keep matched case and written ё intact."""
    plain = _MARK.sub("", replacement)
    if "+" in plain or plain.lower().replace("ё", "е") != source.lower().replace("ё", "е"):
        raise ValueError("Pronunciation rules may only add stress or ё")
    letters = iter(source)
    result = []
    for c in replacement:
        if c == "+":
            result.append(c)
        else:
            old = next(letters)
            result.append(("Ё" if old.isupper() else "ё") if c.lower() == "ё" else old)
    marked = "".join(result)
    for word in _WORD.findall(marked.lower()):
        if word.count("+") > 1 or ("+" in word and "ё" in word and "+ё" not in word):
            if "ё" in source.lower():
                return source
            raise ValueError("Conflicting stress in pronunciation rule")
    return marked


def _compile(rule: PronunciationRule) -> tuple[re.Pattern[str], str]:
    if not rule.pattern or not rule.replacement or type(rule.regex) is not bool:
        raise ValueError("Expected a nonempty pronunciation rule")
    replacement = _ACUTE.sub(r"+\1", rule.replacement)
    if rule.regex:
        pattern = rule.pattern
    else:
        _marked(rule.pattern, replacement)
        pattern = re.escape(rule.pattern)
        replacement = replacement.replace("\\", r"\\")
    compiled = re.compile(_LEFT + "(?:" + pattern + ")" + _RIGHT, re.I)
    compiled.sub(replacement, "")  # Validate group references even before the first match.
    return compiled, replacement


class Pronunciation:
    """One instance per adapter. Only the serialized CPU accentor may be shared."""

    def __init__(
        self,
        backend: Backend,
        config: RussianPronunciation,
        accent_path: str | Path | None = None,
        accent: RussianAccent | None = None,
    ) -> None:
        self._owner = object()
        self._qwen = backend == "qwen"
        if self._qwen and config != RussianPronunciation.qwen():
            raise ValueError("Qwen requires automatic prediction without external rules")
        self.native = config.stress == "auto" and backend == "silero"
        needs_model = config.stress == "ruaccent" or (backend == "f5" and config.stress == "auto")
        if (accent_path is not None) + (accent is not None) != int(needs_model):
            raise ValueError("Supply exactly one accent_path or accent for RUAccent, neither otherwise")
        self._tiers = tuple(
            tuple(map(_compile, tier)) for tier in (config.user, config.domain, _SYSTEM if config.rules else ()) if tier
        )
        self.accent = RussianAccent(accent_path) if accent_path is not None else accent
        self._closed = False

    def close(self) -> None:
        self._closed = True
        self.accent = None

    def prepare(self, value: str | NormalizedText | Reading, *, final: bool = True) -> Reading:
        accent = self.accent  # Retain an in-flight call's resource across concurrent close().
        if self._closed:
            raise RuntimeError("Adapter is closed")
        if isinstance(value, Reading):
            if value._owner is not self._owner:
                raise ValueError("Reading belongs to another adapter")
            return value
        if isinstance(value, NormalizedText):
            original, source = value.original, value.normalized
        else:
            original = source = value
        if self._qwen:
            return Reading(original, _QWEN_MARK.sub(r"\1" + "\u0301", source), (), self._owner)
        if "\u0301" in source:
            source = _ACUTE.sub(r"+\1", source)
        changes: list[tuple[int, int, str]] = []
        # A forced streaming cut is not EOF. Keep anchors from seeing a false ending.
        context = source if final else source + "\x00"
        for tier in self._tiers:
            candidates = []
            for pattern, template in tier:
                for match in pattern.finditer(context):
                    if match.end() <= len(source) and match[0] and "+" not in match[0]:
                        candidates.append((match, template))
            candidates.sort(key=lambda item: (item[0].start(), -item[0].end()))
            for match, template in candidates:
                start, end = match.span()
                if any(start < b and a < end for a, b, _ in changes):
                    continue
                marked = _marked(match[0], match.expand(template))
                if marked != match[0]:
                    changes.append((start, end, marked))
        text = source
        if changes:
            changes.sort()
            pieces: list[str] = []
            offset = 0
            for start, end, marked in changes:
                pieces.extend((source[offset:start], marked))
                offset = end
            pieces.append(source[offset:])
            text = "".join(pieces)
        if accent is not None:
            text = accent.prepare(text).marked
        return Reading(original, text, tuple((source[a:b], marked) for a, b, marked in changes), self._owner)
