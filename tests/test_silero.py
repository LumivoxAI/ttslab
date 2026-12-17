import pytest

from lumivox_ttslab.silero import _phrases


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello, мир!", [("en", "Hello,"), ("ru", "мир!")]),
        ("Hello, +Аня!", [("en", "Hello,"), ("ru", "+Аня!")]),
        ("Привет, hello! Bye.", [("ru", "Привет,"), ("en", "hello! Bye.")]),
        ("ёлка ЁЖ", [("ru", "ёлка ЁЖ")]),
        ("123", [("ru", "один два три")]),
        ("?!", [("ru", "Не могу озвучить этот фрагмент.")]),
        ("Hello 123 мир", [("en", "Hello 123"), ("ru", "мир")]),
    ],
)
def test_phrases_route_script_runs(text: str, expected: list[tuple[str, str]]) -> None:
    assert list(_phrases(text)) == expected


def test_phrases_preserve_punctuation_on_preceding_script() -> None:
    assert list(_phrases("Hi?! Привет... okay")) == [
        ("en", "Hi?!"),
        ("ru", "Привет..."),
        ("en", "okay"),
    ]
