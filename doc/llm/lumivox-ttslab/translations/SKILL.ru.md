---
name: lumivox-ttslab
description: Установка и диагностика lumivox-ttslab, запись PCM в WAV на Python. Не для распознавания речи, воспроизведения на устройстве или запуска Silero.
---

# TTSlab

В Linux с Python 3.13 или 3.14 выполните команду из uv-проекта потребителя. Подставьте путь к клону TTSlab.

```sh
uv add /path/to/ttslab
```

## Запись PCM в WAV

TTSlab записывает готовый монофонический PCM S16LE (`bytes`) в WAV без сжатия.
Передайте путь (`str` или `Path`) и фактическую частоту дискретизации в Гц.
`write_wav` перезаписывает файл и возвращает `None`. Функция не меняет частоту
и не воспроизводит звук. При нечётном числе байтов или недопустимой частоте
до открытия файла возникает `ValueError`, при превышении лимита RIFF — `OverflowError`.

Silero TTS в планах. Голосов, весов, API синтеза и опциональных зависимостей
для моделей пока нет. Для проверки записи без модели выполните пример через
`uv run python` (100 мс тишины):

```python
import wave
from tempfile import TemporaryDirectory
from pathlib import Path

from lumivox_ttslab import write_wav

with TemporaryDirectory() as directory:
    path = Path(directory) / "silence.wav"
    write_wav(path, bytes(9600), sample_rate=48000)
    with wave.open(str(path), "rb") as audio:
        assert audio.getparams()[:4] == (1, 2, 48000, 4800)
```
