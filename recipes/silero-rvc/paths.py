"""Private training tree, separate from the installed inference assets."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = Path(os.environ.get("DATA_ROOT", HERE.parents[2] / "data")).expanduser().resolve()
DATA = SHARED / "research/ttslab/silero-rvc-training"
ROOT = DATA / "run"
