import os
import hashlib
from array import array
from pathlib import Path
from threading import Event
from concurrent.futures import CancelledError

import pytest

from lumivox_ttslab import RussianPronunciation
from lumivox_ttslab.f5 import F5TTS, F5Generation
from lumivox_ttslab.accent import RussianAccent
from lumivox_ttslab.normalization import RussianNormalizer

pytestmark = pytest.mark.model
DATA = Path(os.environ.get("TTSLAB_DATA", Path(__file__).resolve().parents[2] / "data"))
MODELS = DATA / "model/f5"
VOCOS = DATA / "model/vocos/vocos-mel-24khz"
REF = DATA / "reference/yuliya_gorokhova_v2_short"


@pytest.mark.parametrize(
    ("filename", "sha256"),
    [
        (
            "sft_256k/espeech_tts_256k.pt",
            "8a615f95dfc731f31c5d1431b1918c6dee98568cf3bd66cf5fe567ada9b440f3",
        ),
        (
            "rl_v2/espeech_tts_podcaster.pt",
            "2422df03cd4e939411edae06ab063b89340f70a6dee8cdeab812c4add1bdaa6c",
        ),
    ],
    ids=["sft-256k", "rl-v2"],
)
def test_russian_replay_and_stress(filename: str, sha256: str) -> None:
    import torch

    checkpoint = MODELS / filename
    for path, digest in (
        (checkpoint, sha256),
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
    with F5TTS(
        checkpoint,
        checkpoint.parent / "vocab.txt",
        VOCOS,
        pronunciation=RussianPronunciation(stress="none", rules=False),
    ) as model:

        def render(text: str, generation: F5Generation = F5Generation()) -> bytes:
            return model.synthesize(
                text, reference_audio=REF / "data.wav", reference_text=transcript, generation=generation, cancel=cancel
            )

        phrase = prepare("Вот з+амок номер 2.")
        assert "з+амок" in phrase and "2" not in phrase
        before = torch.cuda.get_rng_state()
        original = model.synthesize(phrase, reference_audio=REF / "data.wav", reference_text=transcript)
        assert render(phrase, F5Generation(steps=16)) == original
        assert len(original) % 2 == 0 and max(array("h", original)) > 500
        assert torch.equal(before, torch.cuda.get_rng_state())
        assert render(prepare("Вот зам+ок номер 2.")) != original
        assert render(phrase, F5Generation(seed=0)) != original
        assert render(phrase, F5Generation(steps=32)) != original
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
