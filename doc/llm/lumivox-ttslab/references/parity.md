# Blind Parity listening (checkout only)

For a prepared private study run `python .agent/research/parity_ab.py DIRECTORY`
from the checkout and open `http://127.0.0.1:18761/`. No model is loaded.
Replay both or either clip, choose by prosody, revise before revealing scores.
The 12 pairs use balanced random order, matched loudness and identical text and
seed within each ICL vs X-Vector pair. Reuse the directory to resume; responses
are in `answers.json`. Never publish the server, key, recordings or responses.

To prepare a fresh study use the Qwen setup in the Qwen guide and the pinned project fixtures
only: the exact snapshot under `ROOT/model/qwen3-tts/qwen3-tts-12hz-1.7b-ru-stress-cf/c16b3af3db3095120efc1ebb73f6522442bcb3b1`
and original `ROOT/reference/yuliya_gorokhova_v2_short/{data.wav,data.lab}`.
Run `uv run --extra qwen python .agent/research/parity_render.py --data ROOT`
(in the Lumivox workspace add `--with onnxruntime-gpu==1.25.1` before `python`).
Wait for all pairs and serve the printed directory under `ROOT/research/ttslab`.
