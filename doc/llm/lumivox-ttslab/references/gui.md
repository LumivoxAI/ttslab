# Compare local runs in a browser

The GUI is a checkout-only developer tool, not a consumer dependency. Run `just gui --data /path/to/data` (just 1.54+) and open the URL printed when the server is ready (default `http://127.0.0.1:8080`); `--port` overrides the port. It serves local HTML/CSS/JavaScript with FastAPI, Uvicorn and WebSockets. Keep its dev dependencies in the checkout. The header cycles automatic, light and dark themes; the browser remembers the choice.

The Silero panel enables RVC by default when its dependencies and local deployment artifacts are installed. There is no classic/bridge mode selector. RVC conversion follows the [W640 deployment guide](rvc.md): CUDA, Russian xenia, no English weights and non-windowed pipeline. It does not expose standalone PCM conversion, generic converters, context PCM or source-audio export. Disable RVC for CPU synthesis. Select an installed catalog voice; restart after changing files. Precision can be changed without reloading the voice. Index controls appear only with the optional retrieval extra and compatible index.

The Silero panel can compare complete-clip inference with completed output from `SpeechPipeline.silero()`. This is not realtime: it feeds original text once and collects complete converted segments before playback. TOML includes text offsets and synthesis settings but not reference audio or transcript contents. The RVC setting applies to pipeline segments as well.

Press Ctrl+C once to cancel pending work, finish the current model call or block and release weights. «Нормализовать текст» is available except for VoiceDesign; «Ударения» and «Правила произношения» apply to Silero and F5. Normalization and RUAccent Small start enabled for F5; Silero uses native stress without normalization by default. Missing enabled dependencies or local assets produce an error, not a fallback. Preview shows source, normalized text, effective reading and rule corrections without generating audio or adding history. Private reference transcript text is not logged. See [Russian pronunciation](preparation.md#prepare-russian-pronunciation).

Place trusted local Silero files under the data root or set paths in the panel. Select CPU or an available CUDA GPU. English weights are optional only for non-RVC use. Edit `tools/tts_gui/phrases.toml` and restart to add examples (`[[phrases]]`, unique `name`, nonblank `text`). Click «Создать» twice to inspect reuse; pin A/B, use native controls if autoplay is blocked, and download WAV and TOML separately. Matching attenuates only pinned clips for playback. The local single-user GUI shares up to 12 runs across tabs in memory and evicts the oldest unpinned first.

F5 and Qwen require their own local assets; see [F5](f5.md) and [Qwen](qwen.md). Engine loading is on demand. TOML identifies a reference without its audio or transcript and records `first_pcm_s`, `synthesis_s` through exhaustion and `rtf` (synthesis duration divided by audio duration). Timings exclude setup and playback.

## Fish Speech 1.5

Fish Speech 1.5 in the GUI is an experimental, checkout-only serial listening lane. TTSlab also has a separately installed, opt-in offline API candidate generator; see the [consumer API guide](fish.md). The GUI does not expose that API's fixed-width batch mode. Fish Audio's [weights](https://huggingface.co/fishaudio/fish-speech-1.5/tree/275a984d33c33659e39eed41ff5bcd6e67517f4c) are CC BY-NC-SA 4.0. The [code license](https://github.com/fishaudio/fish-speech/blob/v1.5.0/LICENSE) and [upstream guide](https://github.com/fishaudio/fish-speech/blob/v1.5.0/docs/en/index.md) disagree. These notes cover local evaluation only: no uploads, redistribution, corpus creation or training. Check downstream rights separately. There is no automatic singing filter or automatic quality label.

From the checkout, provision the pinned upstream source and weights explicitly, then start the GUI as usual:

```sh
just fish-setup
just gui
# Alternatively, use the same custom root for both commands:
just fish-setup --data /path/to/data
just gui --data /path/to/data
```

The `[fish]` extra provides all Python dependencies; setup places the verified upstream v1.5.0 source under `model/fish-speech/runtime/fish-speech-1.5.0/` and verified Hugging Face weights under `model/fish-speech/fish-speech-1.5/` in the selected data root. The CLI module requires `--data`; the checkout recipe chooses the data root for its caller. No dependency overlay or additional `uv pip install` is needed. `just gui` uses the checkout environment as usual; no separate GUI environment is needed.

Select Fish and enter raw text. This GUI uses the serial lane and produces one complete mono 44.1 kHz S16LE clip on CUDA in BF16, with no reference input or text-preparation stages. The text limit is 1–600 characters. It does not expose `synthesize_batch`; consumer API batch mode is a separate experimental lane, not the GUI execution path. Defaults are seed 42, temperature 0.6, top-p 0.9 and repetition penalty 1.2; seed accepts uint32 values or browser-random seed selection, and the other controls are bounded to temperature and repetition penalty strictly between 0 and 2, and top-p in (0, 1]. Upstream generation is capped at 1024 new tokens. A seed is a replay setting, not a voice identity guarantee. The runtime runs in a separate resident subprocess; changing settings or running another backend does not make Fish CPU-capable. Use only a compatible CUDA GPU.

### Minimize singing in spoken wake-word examples

1. Select **Fish Speech 1.5**. Use one raw utterance per call. Start with the GUI defaults for consistency, not as an anti-singing preset. Each profile below produced singing in 10 of 20 fully rated pairs, with eight pairs sung by both. Test each exact phrase on several seeds. Keep isolated names, direct calls, conversational lead-ins and related-form negatives separate.

   Choose a template that preserves the required context:

   - **Pause acceptable:** try `Сирена. Включи свет.` first. Use two sentences, capitalizing the command and keeping the final period. Check the actual pause and command onset separately.
   - **Connected direct call:** keep `Сирена, включи свет` and compare `Сирена, включи свет, пожалуйста` if extra words are acceptable. Do not replace every direct call with polite or segmented speech.
   - **Name after a lead-in:** `Привет, Сирена, включи музыку` was spoken on five seeds, but tests a different name position.

   In a local Fish 1.5 listening trial (temperature 0.6, top-p 0.9, repetition penalty 1.2), five matched seeds per command yielded 15/15 speech for two sentences, 8 speech and 7 sung for direct calls, and 13 speech, 1 sung and 1 unclear with `пожалуйста`. Commands: `выключи музыку`, `включи свет`, `включи музыку и включи свет`. For `выключи музыку` the suffix fixed one sung case but introduced another. This is not a guarantee or a test of pause length, stress or word accuracy. Verify new texts on fresh seeds, including negatives such as `За окном завыли сирены`.
2. For a comparison, turn **Авто** off and preselect several seed values. Enter the same seed for both versions of each exact text, including punctuation. Change only the factor under test. To compare sampling profiles, try 0.7/0.7 versus 0.6/0.9 (temperature/top-p) with everything else fixed. Use **Создать** after changing settings; **Повторить** reuses the saved run. Save each original WAV and matching TOML before the 12-entry history rotates. Record failures separately. Do not retry selectively or screen by ASR before counting.
3. Shuffle clips under neutral IDs and hide seed, profile and pair until review. Listen to the whole clip. Mark **singing** if any words are clearly sung to a melody, **speech** for spoken delivery even if shouted, exaggerated, hoarse, hesitant or drawn out, and **unclear** if undecidable. Pitch range, duration, rhythmic speech and ASR matches alone cannot decide. Do not score pleasantness here. Wrong words, stress and clipping are separate checks, not proof of singing.
4. Keep only **speech** for further spoken review; hold unclear cases apart. For a replacement, keep the prompt and try another seed within the approved scope, retaining the original verdict. Report singing / assessable attempts and unclear counts by prompt and profile. Compare matched pairs as both sing, only A, only B, neither, or unresolved. Prefer the profile with fewer singing-only losses if the advantage repeats across prompts; otherwise report no clear preference. A joint change cannot isolate temperature from top-p. Report aggregates, not audio or speaker counts.

## Qwen VoiceDesign

Place the [separate VoiceDesign snapshot](qwen.md#qwen-voicedesign-complete-russian-speech-without-a-reference) under the indicated data root. Select «Qwen VoiceDesign», enter raw Russian text, and choose attributes manually or click «Случайная комбинация». Inspect and edit the instruction before «Создать и слушать». No reference controls or pronunciation preview apply. Randomizing attributes is separate from changing the sampling seed. Keep the instruction fixed to compare seeds, pin A/B, use «Повторить» to replay a history entry, and download the original WAV and TOML with actual instruction and generation settings.
