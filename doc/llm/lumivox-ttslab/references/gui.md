# Compare local runs in a browser

From the TTSlab checkout (not an installed wheel), run
`just gui --data /path/to/data` (just 1.54+) or
`uv run --extra silero --extra qwen --extra f5 --extra rvc --extra rvc-index --extra normalize --extra accent --with onnxruntime-gpu==1.25.1 python -m tools.tts_gui --data /path/to/data` and open
`http://127.0.0.1:8080` (`--port` overrides it). Omit the ONNX `--with` outside
the Lumivox workspace. Keep the dev group for the server, tomli-w and loudness.
The header cycles auto, light and dark themes; the browser remembers the choice.
The local HTML/CSS/JavaScript UI uses FastAPI, Uvicorn and WebSockets (dev group).
Silero starts with RVC enabled, using `default_voice` from `model/rvc/config.toml`
or the first installed ID if that file is absent. Restart after catalog changes.
Disable RVC explicitly for CPU-only synthesis; no silent fallback.
«Точность вычислений» switches the RVC generator between mixed FP16 (default)
and FP32 without reloading weights. History and TOML retain the selection.
The Silero panel supports «SpeechPipeline · обработка сегментами» to compare completed whole-clip inference with the actual `SpeechPipeline.silero()` path. Pipeline mode forces normalization and warmup on and keeps the selected pronunciation profile, then feeds the original text once and collects complete converted segments before playback. It is not realtime. Segment character offsets are included in TOML. Select a voice converter and set pitch, index rate, protection and RMS mix controls; requires CUDA and the [RVC catalog](rvc.md) at startup. The GUI `rvc_context` setting defaults to `true` and applies only with an RVC voice, in both whole-clip and pipeline modes; set it to `false` to disable generated ContentVec context. WAV can export either converted output or 24 kHz source PCM; the original whole-clip mode remains at the voice's native rate.

Press Ctrl+C once to cancel pending work, finish the current model call or block and release weights.
«Нормализовать текст» is available for all engines, «Ударения» and «Правила произношения» for Silero and F5.
Normalization and RUAccent Small start on for F5. Silero uses native stress without normalization by default. The page remembers each engine's switches
separately. Loading F5 replaces Qwen and vice versa. Russian pronunciation settings
are displayed as the effective backend profile; configure stress mode and rule use
there, and inspect the prepared reading plus applied corrections in preview and each
result. Corrections are visible locally only and private reference transcript text
is not logged. Qwen does not receive external stress marks. See
[Russian pronunciation](preparation.md#prepare-russian-pronunciation) for compatible
settings and `Reading` behavior.
Click «Обновить предпросмотр» to see «Исходный», «Нормализованный»,
«Эффективное чтение» and «Правки правил» without loading TTS or creating audio/history.
Only enabled stages run. Missing optional dependencies or Small artifacts show
an error, never a fallback. Generation and replay use the same pipeline and
snapshot effective input. Qwen receives normalized text but no external stress.
Place the pinned weights in `model/silero/` under the data
root or set server paths on the Silero panel. Select CPU (default)
or an available CUDA GPU there. Both voice selectors stay on the main panel.
English is optional. Edit `tools/tts_gui/phrases.toml` and restart to add examples
(`[[phrases]]` with unique `name` and nonblank `text`). Click «Создать» twice;
verify reuse and pin A and B. Play with A/B keys outside inputs or «A → B».
Use native controls if autoplay is blocked. Matching only attenuates measurable
pinned clips for playback. Download WAV and TOML separately and check matching
stems, original samples, text and settings. TOML contains local paths. This local
single-user tool shares 12 runs across tabs in memory, evicting the oldest
unpinned first.

All three engines load on demand. CPU Silero without RVC needs neither CUDA nor Qwen/F5 files.
Select F5, choose «Референс» and «Устройство», then adjust seed, speed
and steps. «Повторить» reuses the saved profile; verify the settings in TOML.
F5 cancellation is checked between Euler steps. Keep the same files for replay;
small numerical differences are possible after switching engines.
Use the hardware and snapshot specified in the Qwen guide. Select Qwen, enter the snapshot directory in
the Qwen panel and select `reference/<id>/data.wav` + `data.lab`
(default `yuliya_gorokhova_v2_short`; reload the page for new directories).
Use 2/4/8 codec frames (default 4); «Весь текст сразу» switches from stepwise
(`None`) to full-text conditioning. Both stream blocks; playback waits for completion.
Changing settings, cancelling or disconnecting discards pending output at a block
boundary (whole call for Silero). Loading another Qwen configuration replaces the old one.
Pin one clip per backend. Check TOML for the reference ID without audio or transcript,
`first_pcm_s` to first nonempty host bytes, `synthesis_s` through exhaustion and
`rtf` = synthesis / audio duration. Timings exclude setup and playback.
