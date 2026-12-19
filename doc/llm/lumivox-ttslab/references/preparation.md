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

`RussianPronunciation` applies deterministic selective rules; it is separate from
number expansion and other normalization. Rules only add stress notation before a
vowel or `ё`, preserve letters and case, and never infer morphology or resolve
contextual `е/ё`. Explicit `+`, combining acute and written `ё` win over user,
domain and system corrections. Within a tier, candidates are ordered leftmost
first, then by longer match, then declaration order. The built-in system rules
are deliberately narrow: `сколько и вс+е` before a real ending or dash, and
`всё равн+о`; there is no global rewrite of `все` or `равно`.

```python
from lumivox_ttslab import RussianPronunciation, PronunciationRule

pronunciation = RussianPronunciation(
    stress="auto", rules=True,
    user=(PronunciationRule("имя", "и+мя"),),
)
without_system_rules = pronunciation.set(rules=False)
assert pronunciation.rules and not without_system_rules.rules
```

`RussianPronunciation(*, stress="auto"|"none"|"ruaccent", rules=True,
user=(), domain=())` is immutable; `.set(**changes)` returns a new config.
`rules` toggles system rules only. `user` and `domain` are tuples of
`PronunciationRule(pattern, replacement, regex=False)`; literal word/phrase and
regex rules are case-insensitive, and regex replacements support backreferences.
Reuse the same config safely. `RussianPronunciation.silero()` recommends auto
stress with rules; `.f5()` recommends RUAccent with rules; `.qwen()` recommends
auto with rules disabled. Configuration compiles rules but does not load model
artifacts.

Install `[accent]` and provide local Small assets at setup; there are no implicit
downloads. To retrieve the trusted snapshot once outside the library:

```sh
uv add '/path/to/ttslab[accent]'
export RUACCENT_DIR=/path/to/local/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a
uvx --from huggingface_hub hf download ruaccent/accentuator-v2 \
  --revision 570b67d7dd5f76feeccaee992aada4b3cd7aac3a --local-dir "$RUACCENT_DIR" \
  --include 'homograph_small/*' 'stress_small/*' stress_patch.json.gz
```

Reuse one CPU `RussianAccent` instance (`threads=4` by default, positive); it
serializes inference and can be shared by adapters. An adapter constructs and
owns an accentor created from `accent_path`; an `accent=` instance is borrowed
and remains caller-owned. Silero accepts `auto`, `none` or `ruaccent`; `none`
disables native stress and ё processing. F5 accepts the same modes, with both
`auto` and `ruaccent` using Small and `none` skipping it. Qwen accepts only
`stress="auto", rules=False` and rejects external stress and custom rules. Do
not run two full accentors.

Low-level adapters accept strings and prepare them according to their config;
`model.prepare(text)` returns a `Reading(original, text, corrections)`. Passing
that `Reading` to the same adapter's `synthesize` bypasses preparation, as does
passing legacy `AccentedText` to Silero. F5 prepares reference transcript and
target consistently. Keep `original` for display and source offsets; the prepared
string is model input. See [Silero](silero.md), [F5](f5.md), [Qwen](qwen.md) and
[SpeechPipeline](pipeline.md) for backend-specific setup and ownership.
