"""Sentence joins for the SHA-pinned v5_6_ru package at 24 kHz."""

import re
from typing import Any

# Measured left support of the pinned vocoder, not silence to publish.
_SUPPORT = 27
_HOP = 300
_STATEMENT = re.compile(r"[+а-яё][+а-яё ,:;–—-]*\.", re.I)


def statement(text: str) -> bool:
    return _STATEMENT.fullmatch(text) is not None


class Unaligned(Exception):
    """The combined plan cannot safely replace independent synthesis."""


def _words(text: str) -> list[str]:
    return re.findall("[а-я]+", text.lower().replace("ё", "е").replace("+", ""))


class SuffixModel:
    """Proxy only the final JIT call; keep the package's stress and pitch refinement."""

    def __init__(self, package: Any) -> None:
        import torch

        self.package = package
        self.model = model = package.models[0]
        graph = model.graph.copy()
        result = next(graph.outputs()).node()
        audio, durations = result.inputs()
        vocoder = audio.node()
        features = list(vocoder.inputs())[1]
        graph.eraseOutput(0)
        result.destroy()
        vocoder.destroy()
        graph.registerOutput(features)
        graph.registerOutput(durations)
        graph.makeMultiOutputIntoTuple()
        torch._C._jit_pass_dce(graph)
        graph.lint()
        self.plan = torch._C._create_function_from_graph("silero_plan", graph)
        self.defaults = {a.name: a.default_value for a in model.forward.schema.arguments if a.has_default_value()}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.model, name)

    def render(self, left: str, text: str, **kwargs: Any) -> Any:
        # The adapter lock covers the entire temporary substitution.
        self.expected = _words(left), _words(text)
        self.package.models[0] = self
        try:
            return self.package.apply_tts(text=f"{left} {text}", **kwargs)
        finally:
            self.package.models[0] = self.model
            del self.expected

    def __call__(self, **kwargs: Any) -> tuple[Any, Any]:
        sequence = kwargs["sequence"][0]
        spans, sentences = self.package.token_sent_spans(sequence)
        if len(spans) != 2 or tuple(map(_words, sentences)) != self.expected:
            raise Unaligned
        # Keep the separator space for the onset, not the preceding period's pause.
        boundary = spans[0][1]
        if spans[1][0] != boundary + 1 or not sentences[0].endswith("."):
            raise Unaligned
        features, durations = self.plan(self.model, **(self.defaults | kwargs))
        frames = features.size(-1)
        counts = durations[0].tolist()
        if len(counts) != sequence.numel() or sum(counts) != frames or any(n < 0 or int(n) != n for n in counts):
            raise Unaligned
        start = int(sum(counts[:boundary]))
        if start < _SUPPORT or counts[boundary] <= 0 or not sum(counts[boundary + 1 : -2]):
            raise Unaligned
        window = features[..., start - _SUPPORT :]
        audio = self.model.vocoder(window, 24000, 0.0, True)
        if audio.size(-1) != window.size(-1) * _HOP:
            raise Unaligned
        return audio[..., _SUPPORT * _HOP :], durations
