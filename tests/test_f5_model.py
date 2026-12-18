import os
import hashlib
from array import array
from pathlib import Path
from threading import Event
from concurrent.futures import CancelledError

import pytest

from lumivox_ttslab.f5 import F5TTS, F5Generation
from lumivox_ttslab.accent import RussianAccent
from lumivox_ttslab.normalization import RussianNormalizer

pytestmark = pytest.mark.model
DATA = Path(os.environ.get("TTSLAB_DATA", Path(__file__).resolve().parents[2] / "data"))
MODEL = DATA / "model/f5/rl_v2"
VOCOS = DATA / "model/vocos/vocos-mel-24khz"
REF = DATA / "reference/yuliya_gorokhova_v2_short"


def test_russian_replay_and_stress() -> None:
    import torch

    checkpoint = MODEL / "espeech_tts_podcaster.pt"
    for path, digest in (
        (checkpoint, "2422df03cd4e939411edae06ab063b89340f70a6dee8cdeab812c4add1bdaa6c"),
        (VOCOS / "pytorch_model.bin", "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a"),
    ):
        with path.open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == digest
    normalizer = RussianNormalizer()
    accent = RussianAccent(DATA / "model/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a")

    def prepare(text: str) -> str:
        return accent.prepare(normalizer.prepare(text)).marked

    transcript = prepare((REF / "data.lab").read_text())
    cancel = Event()
    with F5TTS(checkpoint, MODEL / "vocab.txt", VOCOS) as model:

        def render(text: str, generation: F5Generation = F5Generation()) -> bytes:
            return model.synthesize(
                text, reference_audio=REF / "data.wav", reference_text=transcript, generation=generation, cancel=cancel
            )

        phrase = prepare("Вот з+амок номер 2.")
        assert "з+амок" in phrase and "2" not in phrase
        before = torch.cuda.get_rng_state()
        original = render(phrase)
        assert len(original) % 2 == 0 and max(array("h", original)) > 500
        assert torch.equal(before, torch.cuda.get_rng_state())
        assert render(prepare("Вот зам+ок номер 2.")) != original
        assert render(phrase, F5Generation(seed=0)) != original
        assert render(phrase, F5Generation(steps=16)) != original
        assert len(render(phrase, F5Generation(speed=1.5))) < len(original)
        with pytest.raises(ValueError, match="30 seconds"):
            render("а" * 600)
        cancel.set()
        with pytest.raises(CancelledError):
            render(phrase)
        cancel.clear()
        assert render(phrase) == original
        resident = torch.cuda.memory_allocated()
    assert torch.cuda.memory_allocated() < resident
    with pytest.raises(RuntimeError, match="closed"):
        render(phrase)
