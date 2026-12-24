import os
from pathlib import Path

import pytest

from lumivox_ttslab.fish import FishSpeechTTS, FishGeneration

pytestmark = pytest.mark.model
DATA = Path(os.environ.get("TTSLAB_DATA", Path(__file__).resolve().parents[2] / "data"))
MODEL = DATA / "model/fish-speech/fish-speech-1.5"


def test_fish_reorders_groups_without_reassigning_seeds() -> None:
    call = "Сирена."
    texts = [call, "За окном завыли сирены.", call, call]
    settings = [
        FishGeneration(seed=42),
        FishGeneration(seed=0),
        FishGeneration(seed=2**32 - 1),
        FishGeneration(seed=42, temperature=0.8, top_p=0.7),
    ]
    with FishSpeechTTS(MODEL) as tts:
        outputs = tts.synthesize_batch(texts, generation=settings)
        assert len(outputs) == len(texts)
        assert all(isinstance(item, bytes) and item and len(item) % 2 == 0 for item in outputs)
        assert len(set(outputs)) == len(outputs)
        assert tts.synthesize_batch(texts[::-1], generation=settings[::-1]) == outputs[::-1]
        with pytest.raises(ValueError, match="128"):
            tts.synthesize_batch([call, "включи свет " * 49])
        with pytest.raises(ValueError):
            tts.synthesize_batch([call, " "])
        with pytest.raises(ValueError):
            tts.synthesize_batch([call] * 257)
        with pytest.raises(ValueError):
            tts.synthesize_batch([call], generation=settings)
        assert tts.synthesize_batch([call] * 17, generation=settings[0]) == [outputs[0]] * 17
        assert tts.synthesize(call, generation=settings[0]) == outputs[0]
    tts.close()
    with pytest.raises(RuntimeError, match="closed"):
        tts.synthesize(call)
