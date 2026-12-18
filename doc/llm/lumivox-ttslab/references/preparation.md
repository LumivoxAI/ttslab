# Normalize Russian text

Install `uv add '/path/to/ttslab[normalize]'`. This uses
[NormNorm 0.2.1](https://github.com/usunrise88/NormNorm), a GitHub
wheel for Linux x86_64 with glibc 2.34+. It needs no model weights and performs
no downloads. Only the separate accent stage restores contextual ё.
Both stages are optional and off by default.

```python
from lumivox_ttslab.normalization import RussianNormalizer

normalizer = RussianNormalizer()
result = normalizer.prepare("Встреча 12.05 в 14:30, температура +5 °C.")
assert result.original == "Встреча 12.05 в 14:30, температура +5 °C."
assert normalizer.prepare("2 + 2").normalized == "два плюс два"
assert normalizer.prepare("+5 °C").normalized == "плюс пять градусов Цельсия"
assert normalizer.prepare("C++").normalized == "C++"
print(result.normalized)
```

`NormalizedText` is frozen, preserving exact `.original` and `.normalized`
strings, including manual stress. Reuse one normalizer. Check ambiguous units,
addresses and case endings; `C++` stays literal with no spoken-form guarantee.
With `[normalize,accent]`, use `accent.prepare(result)` after loading `accent`
as below. This keeps the written original. Pass the final `AccentedText` to
Silero to disable native stress/ё/homograph prediction. To bypass either stage,
pass the original string to the accentor or `result.normalized` to Silero.
For Qwen pass a string, not `AccentedText`; see the checkpoint exception below.

## Prepare Russian pronunciation

Use local [RUAccent Small](https://huggingface.co/ruaccent/accentuator-v2) (MIT)
without a synthesizer. Download the trusted snapshot once outside the library:

```sh
uv add '/path/to/ttslab[accent]'
export RUACCENT_DIR=/path/to/local/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a
uvx --from huggingface_hub hf download ruaccent/accentuator-v2 \
  --revision 570b67d7dd5f76feeccaee992aada4b3cd7aac3a --local-dir "$RUACCENT_DIR" \
  --include 'homograph_small/*' 'stress_small/*' stress_patch.json.gz
```

Reuse one CPU instance (`threads=4` by default, positive; optional `logger=`).
Missing model directories fail locally. Expand numbers and abbreviations first.

```python
import os
from lumivox_ttslab.accent import RussianAccent

accent = RussianAccent(os.environ["RUACCENT_DIR"])
prepared = accent.prepare("Пока я в душе, выключи чайник.")
assert "д+уше" in prepared.marked and "душе" in prepared.original
```

`AccentedText` retains the exact original. `.marked` restores ё and uses `+`
before a stressed vowel. Manual `+` and combining acute marks take precedence.
For Silero use `[accent,silero]`, set `SILERO_RU` to the local Russian model file and pass the object,
not `.marked`, to disable native Russian stress, ё and homograph prediction:

```python
from lumivox_ttslab.silero import SileroTTS

with SileroTTS(os.environ["SILERO_RU"]) as tts:
    assert next(tts.synthesize(prepared))
```

The character limit includes marks. Pass the original string to bypass external
processing. For the supported Qwen checkpoint only, pass `.marked` for conversion
to combining accents. Do not assume other engines understand `+`. Check the text
first, then listen: a correct mark does not guarantee correct speech.
