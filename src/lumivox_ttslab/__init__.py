"""Embeddable text-to-speech components."""

from .sinks import write_wav
from ._speech import BusyError, InputTooLong, SynthesisError, UnsupportedText
from .loudness import NormalizationResult, measure_loudness, normalize_loudness
from .pipeline import Audio, SpeechStream, SpeechPipeline

__all__ = [
    "Audio",
    "BusyError",
    "InputTooLong",
    "NormalizationResult",
    "SpeechPipeline",
    "SpeechStream",
    "SynthesisError",
    "UnsupportedText",
    "measure_loudness",
    "normalize_loudness",
    "write_wav",
]
