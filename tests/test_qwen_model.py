import os
import hashlib
from typing import Any
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from concurrent.futures import CancelledError

import pytest

from lumivox_ttslab.qwen import QwenTTS, QwenGeneration

pytestmark = pytest.mark.model
DATA = Path(os.environ.get("TTSLAB_DATA", Path(__file__).resolve().parents[2] / "data"))
MODEL = DATA / "model/qwen3-tts/qwen3-tts-12hz-1.7b-ru-stress-cf/c16b3af3db3095120efc1ebb73f6522442bcb3b1"
REF = DATA / "reference/yuliya_gorokhova_v2_short"


def test_streaming_russian_icl() -> None:
    import torch

    for path, digest in (
        (MODEL / "model.safetensors", "3bd0eb6fe97120d8039a138032f72d238f366f57392a6f99a849103c3839f51b"),
        (
            MODEL / "speech_tokenizer/model.safetensors",
            "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258",
        ),
        (REF / "data.wav", "c1101814582078dc0a74edeca65344fce533be33aaa8e770b03a76686adf5e8f"),
        (REF / "data.lab", "dbcb84f816c63ffde380aa158fe292315d58628ef1368a93507fdd19edd2c657"),
    ):
        with path.open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == digest
    study = DATA / "research/ttslab"
    study.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=study) as tmp, torch.random.fork_rng():
        audio, text = Path(tmp) / "data.wav", Path(tmp) / "data.lab"
        audio.write_bytes((REF / audio.name).read_bytes())
        text.write_bytes((REF / text.name).read_bytes())
        torch.manual_seed(42)
        with QwenTTS(MODEL, reference_audio=audio, reference_text=text) as tts:
            _exercise(tts, audio, text)
            resident = torch.cuda.memory_allocated()
            active = tts.synthesize("Доброе утро!")
            assert next(active)
        with pytest.raises(CancelledError):
            next(active)
        assert torch.cuda.memory_allocated() < resident


def _exercise(tts: QwenTTS, audio: Path, text: Path) -> None:
    import torch

    engine = tts._engine
    tokenizer = engine.model.processor.tokenizer
    tokenize = type(tokenizer).__call__
    seen: list[str] = []

    def observe(self: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
        if self is tokenizer and "C++" in inputs[0]:
            seen.append(inputs[0])
        return tokenize(self, inputs, *args, **kwargs)

    graph = engine.talker_graph.graph
    with (
        patch.object(type(tokenizer), "__call__", observe),
        patch.object(graph, "replay", wraps=graph.replay) as replay,
        patch.object(
            engine.model, "create_voice_clone_prompt", wraps=engine.model.create_voice_clone_prompt
        ) as prepare,
    ):
        with pytest.raises(ValueError):
            next(tts.synthesize("а" * 601))
        phrase = "Добрый день, чем я могу помочь?"
        before = torch.cuda.get_rng_state()
        stream = tts.synthesize(phrase)
        first = next(stream)
        assert torch.equal(before, torch.cuda.get_rng_state())
        torch.rand(8, device="cuda")
        between = torch.cuda.get_rng_state()
        assert len(first) == 7680 * 2 and replay.call_count == 4
        reference = [first, *stream]
        assert len(reference) > 1 and replay.call_count > 4 and all(reference)
        interrupted = tts.synthesize("з+амок, зам+ок, за́мок, +Аня, м+у́ка, +Ёж! 2+2, C++")
        assert next(interrupted)
        interrupted.close()
        assert seen == [
            "<|im_start|>assistant\nза́мок, замо́к, за́мок, А́ня, му́ка, Ё́ж! 2+2, C++<|im_end|>\n<|im_start|>assistant\n"
        ]
        assert torch.equal(between, torch.cuda.get_rng_state())
        assert list(tts.synthesize(phrase, generation=QwenGeneration(seed=0))) != reference
        assert list(tts.synthesize(phrase)) == reference
        prepare.assert_not_called()
        changed = bytearray(audio.read_bytes())
        changed[-2] ^= 1
        audio.write_bytes(changed)
        for index in (1, 2):
            if index == 2:
                text.write_text(text.read_text().strip() + ".")
            stream = tts.synthesize(phrase)
            assert next(stream)
            stream.close()
            assert prepare.call_count == index
