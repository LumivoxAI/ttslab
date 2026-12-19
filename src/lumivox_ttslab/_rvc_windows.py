"""Convert Russian Silero windows on a common 24 kHz sample grid."""

from threading import Event
from collections.abc import Iterator
from concurrent.futures import CancelledError

import numpy as np

from .rvc import RVCVoice, RVCContext
from .pronunciation import Reading
from ._silero_renderer import SileroRenderer

# Byte offsets, aligned to ContentVec's 20 ms frames. Keep 640 ms on each
# side of the join, blending only its first 20 ms. Never scale by clip length:
# the converter loses a partial frame at the end of each independent call.
_FRAME = 480 * 2
_MARGIN = 32 * _FRAME
_FIRST = 64 * _FRAME
_STEP = 160 * _FRAME
_FADE = np.linspace(0, 1, _FRAME // 2)


def converted_blocks(
    source: SileroRenderer, voice: RVCVoice, context: RVCContext | None, prepared: Reading, cancel: Event
) -> Iterator[tuple[bytes, bool]]:
    def convert(pcm: bytes) -> bytes:
        return voice.convert(
            pcm, sample_rate=24000, output_sample_rate=24000, context=context, cancelled=cancel.is_set
        ).pcm

    pending = bytearray()
    tail = b""
    edge = _FIRST
    for pcm, final in source.blocks(prepared, cancel):
        if final and not pending:
            # Short plans and mixed-script segments arrive as one complete recording.
            yield convert(pcm), True
            return
        pending.extend(pcm)
        while final or len(pending) >= edge + _MARGIN:
            last = final and len(pending) <= edge + _MARGIN
            audio = convert(bytes(memoryview(pending)[: edge + _MARGIN]))
            stop = len(audio) if last else edge
            if tail:
                left = np.frombuffer(tail, "<i2")
                right = np.frombuffer(audio, "<i2", count=_FRAME // 2, offset=_MARGIN)
                blend = np.rint(left * (1 - _FADE) + right * _FADE).astype("<i2")
                block = b"".join((blend, memoryview(audio)[_MARGIN + _FRAME : stop]))
            else:
                block = audio[:stop]
            yield block, last
            if last:
                return
            tail = audio[edge : edge + _FRAME]
            del pending[: edge - _MARGIN]
            edge = _MARGIN + _STEP
        if cancel.is_set():
            raise CancelledError
