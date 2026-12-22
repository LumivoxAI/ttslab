---
language: ru
license: cc-by-nc-sa-4.0
tags:
- voice-conversion
- silero
- rvc
---

# Lumivox Silero → RVC bridge v1.0.0

W640 is a 25.4M-parameter adapter, not a standalone synthesizer or a voice.
It maps Russian Silero v5_6_ru xenia acoustic states (80 Hz) to RVC v2
content features (50 Hz), pitch and voicing (100 Hz). Temporal convolutions
and bidirectional attention need a whole segment. No source waveform,
ContentVec or RMVPE is needed at inference.

## Installation

Download `model.safetensors` and `model.sha256` from this revision into
`bridge/` under the TTSlab RVC root. Verify the weights against SHA-256
`a6dad13e1f0afb84ade58cb8a247a6c7a109e397872c7aa9ec2422d4957fa9c8`.
Install Silero and an authorized RVC v2 F0 voice separately. Follow the
[TTSlab integration guide](https://github.com/LumivoxAI/ttslab/blob/ffb3b322b24b54148161f243a2cead2fd8466de4/doc/en/index.md#rvc-voice-conversion).
Use CUDA, Russian xenia and non-windowed synthesis. English, mixed text
and segments lasting 41 seconds or longer are unsupported.

## Training and evaluation

Trained on 22,016 Russian texts (about 18 hours of synthetic speech).
The first stage used 9,216 examples; the second mixed new examples with
replay. This is the quality03 EMA checkpoint selected at +3,000 updates.
On 20 held-out probes the adapter reached feature cosine similarity 0.9515,
1.54% voicing error and 5.34 Hz post-gating pitch MAE. These are teacher
agreement metrics, not guarantees of naturalness or pronunciation.
See the [training recipe](https://github.com/LumivoxAI/ttslab/tree/ffb3b322b24b54148161f243a2cead2fd8466de4/recipes/silero-rvc).

## Credits and terms

LumivoxAI releases these adapter weights under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Credit the authors, identify changes, use non-commercially and share adaptations alike.

- [Silero Models](https://github.com/snakers4/silero-models) by the Silero team, CC BY-NC-SA 4.0: synthetic speech and pre-vocoder states.
- [UD Russian SynTagRus](https://github.com/UniversalDependencies/UD_Russian-SynTagRus) (Droganova, Lyashevskaya, Zeman and contributors), CC BY-NC-SA 4.0: selected and prepared Russian text, including clauses for context.
- [ContentVec](https://github.com/auspicious3000/contentvec) via [Applio](https://huggingface.co/IAHispano/Applio/tree/fa013c74c160d5d9964da9b128b0485f3312a105) and [RMVPE](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/e6d0c1a17da07c33557852f9dfa2bd44cc75737d): teacher features and pitch targets.

No third-party weights, voice generators, recordings or training texts are distributed here. Separate terms apply to external models and voices.
