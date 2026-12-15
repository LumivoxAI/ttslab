import pytest

from lumivox_ttslab.silero import _phrases


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello, мир!", [("en_0", "Hello,"), ("xenia", "мир!")]),
        ("Привет, hello! Bye.", [("xenia", "Привет,"), ("en_0", "hello! Bye.")]),
        ("ёлка ЁЖ", [("xenia", "ёлка ЁЖ")]),
        ("123", [("xenia", "один два три")]),
        ("?!", [("xenia", "Не могу озвучить этот фрагмент.")]),
        ("Hello 123 мир", [("en_0", "Hello 123"), ("xenia", "мир")]),
    ],
)
def test_phrases_route_script_runs(text: str, expected: list[tuple[str, str]]) -> None:
    assert list(_phrases(text)) == expected


def test_phrases_preserve_punctuation_on_preceding_script() -> None:
    assert list(_phrases("Hi?! Привет... okay")) == [
        ("en_0", "Hi?!"),
        ("xenia", "Привет..."),
        ("en_0", "okay"),
    ]
