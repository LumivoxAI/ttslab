# TTSlab

[Разработка](development.md) · [English](../en/index.md) · [Русский](../ru/index.md)

Установите TTSlab в uv-проект потребителя из доверенного источника пакета или развёртывания; дополнения инференса выбираются в окружении проекта. Файлы моделей для выполнения поставляются отдельно из доверенного развёртывания, а не берутся из этой документации и не скачиваются автоматически. Для настройки RVC потребителю не нужен клон репозитория.

Для прослушивания A/B из клона используйте [локальный интерфейс](development.md#прослушивание). GUI Fish только из клона работает в последовательной ветке. Отдельный opt-in API для потребителя позволяет генерировать офлайн-кандидатов; см. [Fish Speech 1.5](#генерация-офлайн-кандидатов-с-fish-speech-15).

## Запись PCM в WAV

TTSlab записывает готовый монофонический PCM S16LE (`bytes`) в WAV без сжатия.
Передайте путь (`str` или `Path`) и фактическую частоту дискретизации в Гц.
`write_wav` перезаписывает файл и возвращает `None`. Функция не меняет частоту
и не воспроизводит звук. При нечётном числе байтов или недопустимой частоте
до открытия файла возникает `ValueError`, при превышении лимита RIFF — `OverflowError`.

## Измерение и выравнивание громкости готовых записей

Установите `uv add '/path/to/ttslab[loudness]'` (NumPy и нативный wheel
`loudness`, без модели). Для обоих дополнений укажите `[silero,loudness]`.
Без дополнения измерение полного блока вызывает `ImportError`. Передавайте
целую запись моно S16LE (`bytes`) и фактическую целую частоту от 8000 до
96000 Гц, кратную 10. Не буферизуйте живой ответ и не выравнивайте фрагменты.
Синтез и запись WAV сами громкость не меняют.

```python
import math
import struct
from lumivox_ttslab import measure_loudness, normalize_loudness

pcm = b"".join(struct.pack("<h", round(3276.8 * math.sin(math.tau * i / 24))) for i in range(24000))
level = measure_loudness(pcm, sample_rate=24000)
assert level is not None and abs(level + 23) < 0.15
result = normalize_loudness(pcm, sample_rate=24000, target_lufs=-26)
assert result.output_lufs is not None and abs(result.output_lufs + 26) < 0.2
assert result.input_lufs == level and result.gain_db < 0 and len(result.pcm) == len(pcm)
```

Интегральная громкость по BS.1770 — `float` в LUFS. Для пустого ввода, записей
короче 400 мс, тишины и сигнала ниже порога измерения результат — `None`,
нормализация оставляет запись без изменений. Нечётное число байтов, неверная
частота, бесконечность, NaN или `bool` вместо цели вызывают `ValueError`.
Явно задайте конечную цель; для сравнения выберите минимум измеренных уровней.
Неизменяемый `NormalizationResult` содержит PCM той же длины и частоты, исходные
и повторно измеренные выходные LUFS (возможен `None`), постоянное усиление в дБ
до округления к ближайшему целому, при равенстве — к чётному. Компрессии нет.
Усиление ограничено +12 дБ, ниже −50 LUFS оно запрещено. При необходимости
измеримая запись ослабляется до пика отсчётов ≤ −1 dBFS. Это не гарантия true peak.
Проверяйте достигнутый уровень: ограничения, квантование и порог измерения
могут помешать точному совпадению.

## Генерация офлайн-кандидатов с Fish Speech 1.5

Fish Speech 1.5 — это **опциональный офлайн-генератор кандидатов**, отдельный от GUI для прослушивания, работающего только из клона. Установите доверенный пакет TTSlab в uv-проект потребителя; клон TTSlab и GUI не нужны:

```sh
uv add '/path/to/ttslab[fish]'
uv run python -m lumivox_ttslab.fish_setup --data /data
```

Нужна видеокарта NVIDIA с аппаратной поддержкой BF16 и драйвером, совместимым с CUDA 12.8. Замените `/data` на свой каталог данных. Дополнение `[fish]` предоставляет все зависимости Python; отдельный overlay зависимостей или шаг `uv pip install` не нужен. Явно подготовьте файлы из доверенного источника. В этом примере каталог модели — `/data/model/fish-speech/fish-speech-1.5/`, а рабочий процесс исполняет доверенный код из `/data/model/fish-speech/runtime/fish-speech-1.5.0/` (код upstream). Для CLI модуля обязателен `--data`; доступны `uv run python -m lumivox_ttslab.fish_setup --data /data` и установленная консольная команда `fish-setup --data /data`. Настройка загружает только закреплённый код upstream и веса модели; во время синтеза файлы автоматически не загружаются. Перед использованием изучите [лицензию кода upstream v1.5.0](https://github.com/fishaudio/fish-speech/blob/v1.5.0/LICENSE), [руководство upstream](https://github.com/fishaudio/fish-speech/blob/v1.5.0/docs/en/index.md) и [закреплённые файлы модели](https://huggingface.co/fishaudio/fish-speech-1.5/tree/275a984d33c33659e39eed41ff5bcd6e67517f4c): лицензия кода и руководство upstream расходятся, а на веса распространяется CC BY-NC-SA 4.0. Это не подразумевает разрешения на конкретное использование сгенерированных файлов, голосовых материалов или запросов. Храните входы, результаты и производные материалы локально, если у вас нет отдельного разрешения.

```python
from pathlib import Path
from lumivox_ttslab.fish import FishError, FishGeneration, FishSpeechTTS

model = Path("/data/model/fish-speech/fish-speech-1.5")
with FishSpeechTTS(model, device="cuda", mode="batch") as tts:
    pcm = tts.synthesize("Сирена. Включи свет.",
                         generation=FishGeneration(seed=42))
    assert tts.sample_rate == 44100 and pcm and len(pcm) % 2 == 0
    texts = ["Сирена.", "Сирена. Включи свет."]
    profiles = [FishGeneration(seed=43), FishGeneration(seed=44)]
    for i, item in enumerate(tts.synthesize_batch(texts, generation=profiles)):
        if isinstance(item, FishError):
            print(i, str(item))
        else:
            print(i, len(item) // 2, "samples")
```

`FishSpeechTTS(model: str | Path, *, device="cuda", mode="batch"|"serial", logger=None)` — контекстный менеджер; `close()` идемпотентен. `FishSpeechTTS`, `FishGeneration` и `FishError` экспортируются из `lumivox_ttslab.fish`. Он возвращает готовые монофонические байты PCM S16LE 44,1 кГц, не воспроизводит и не записывает звук. `FishGeneration` по умолчанию задаёт seed 42, temperature 0.6, top-p 0.9 и repetition penalty 1.2; temperature и repetition penalty строго между 0 и 2, top-p в (0, 1], seed — uint32. Выбирайте и записывайте seed явно. Это параметр воспроизведения эксперимента, а не идентификатор говорящего и не гарантия одинакового аудио между режимами, ширинами пакета или версиями runtime.

`mode="serial"` — исходная последовательная ветка, аналогичная одному вызову GUI. `mode="batch"` — экспериментальная CUDA graph ветка с фиксированной шириной 16; она объединяет только совместимые длины prompt и параметры семплирования (seed у элементов независим). `synthesize_batch(texts, *, generation=...)` сохраняет порядок для 1–256 текстов. Передайте один `FishGeneration` для рассылки параметров всем элементам или по одному на каждый текст; последовательность параметров должна иметь длину списка текстов. При ошибке для элемента возвращается `FishError`, а не подставляется другой результат. Ограничения batch: каждый обрезанный по краям текст содержит 1–600 символов, текст с prompt — не более 128 закодированных позиций. В serial остаётся лимит 1–600 символов без ограничения 128 позиций batch. Оба режима ограничивают генерацию 1024 новыми токенами. Ошибки входных данных вызывают `ValueError` до инференса; ошибка аудио одиночного вызова — `FishError`.

Пропускная способность batch зависит от GPU, длины prompt, группировки и нагрузки; не считайте пакетирование ускорением для любого вызова и не переносите показатели пилота на другие условия. Точное аудио batch и serial может различаться даже при одинаковом seed. API автоматически не ставит метки качества, не проверяет слова, не обнаруживает пение и не гарантирует речь, естественную просодию, правильные ударения, начало команды, идентичность голоса или эквивалентность другому движку. Отбор выполняет приложение. Выборочно прослушивайте как принятые, так и отклонённые записи. Сбой рабочего процесса или нехватка памяти GPU прерывают весь вызов; устраните причину и создайте экземпляр заново. Проверяйте слова команд, пропуски, обрезанное начало и ложные срабатывания на посторонних или отрицательных запросах; не смешивайте отрицательные примеры с положительными обращениями. Отличайте разговорную просодию от пения; совпадение ASR, высота тона или разнообразие форм волны сами по себе не подтверждают качество. Не считайте сгенерированные файлы эталоном и не используйте их для автоматической разметки обучения. Избегайте выборочных повторов; учитывайте ошибки и неопределённые случаи.

Fish может петь даже команды, задуманные как речь; в небольшой локальной проверке пунктуация с двумя предложениями часто помогала, но это не гарантированное средство и меняет контекст и время. Руководство по прослушиванию и различия GUI, работающего только в serial, см. в [заметках о Fish GUI и QC](../llm/lumivox-ttslab/references/gui.md#fish-speech-15).

## Синтез русской речи с F5-TTS

Установите `uv add '/path/to/ttslab[f5]'` для синтеза. Для подготовки текста,
как в GUI, используйте `uv add '/path/to/ttslab[f5,normalize,accent]'`. F5-TTS требует GPU NVIDIA с
PyTorch для CUDA и совместимым драйвером. Дополнение `[f5]` закрепляет Torch и
torchaudio 2.10.0, Vocos 0.1.0 и устанавливает soundfile с NumPy. Явно укажите
локальные checkpoint, словарь и каталог Vocos; адаптер не скачивает веса. Выберите ESpeech SFT-256K или RL-V2. Их словарь общий; также нужен
[charactr/vocos-mel-24khz](https://huggingface.co/charactr/vocos-mel-24khz).
Структура относительно корня данных:

```text
model/f5/sft_256k/espeech_tts_256k.pt
model/f5/sft_256k/vocab.txt -> ../rl_v2/vocab.txt
model/f5/rl_v2/espeech_tts_podcaster.pt
model/f5/rl_v2/vocab.txt
model/vocos/vocos-mel-24khz/config.yaml
model/vocos/vocos-mel-24khz/pytorch_model.bin
```
SFT-256K — [ESpeech-TTS-1_SFT-256K](https://huggingface.co/ESpeech/ESpeech-TTS-1_SFT-256K/tree/2bd8087e9b7e3a89e7b546e2fb1893f2f0ba137c)
(Apache-2.0), SHA-256 checkpoint
`8a615f95dfc731f31c5d1431b1918c6dee98568cf3bd66cf5fe567ada9b440f3`.
Словарь upstream побайтно совпадает с RL-V2 (`2a05f992e00af9b0bd3800a8d23e78d520dbd705284ed2eedb5f4bd29398fa3c`);
используйте общий файл или его идентичную проверенную копию. RL-V2 —
[ESpeech-TTS-1_RL-V2](https://huggingface.co/ESpeech/ESpeech-TTS-1_RL-V2/tree/f582b6e5897fe8a5835059405a8439d13bdf7684)
(Apache-2.0); локальное `espeech_tts_podcaster.pt` соответствует upstream
`espeech_tts_rlv2.pt`, SHA-256
`2422df03cd4e939411edae06ab063b89340f70a6dee8cdeab812c4add1bdaa6c`.
SHA-256 `config.yaml` и `pytorch_model.bin` Vocos —
`da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc` и
`97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a`.
Артефакты и референсы не включены; проверьте условия upstream модели и вокодера.


Используйте локальный моно WAV одного диктора с дословной UTF-8 расшифровкой в
`reference/<id>/data.wav` и `reference/<id>/data.lab`. Храните разрешённые
референсы локально; длительность аудио не более 12 секунд. API синхронно
синтезирует одну целую фразу (не более 600 знаков без крайних пробелов и
расчётных 30 секунд вместе с референсом), возвращая готовый моно PCM S16LE,
24 кГц. Это не потоковый синтез: готовый PCM не
является инкрементальной генерацией.

```python
from pathlib import Path
from lumivox_ttslab.f5 import F5Generation, F5TTS
from lumivox_ttslab import RussianPronunciation

root = Path("/local/data")
pronunciation = RussianPronunciation.f5()
with F5TTS(root / "model/f5/sft_256k/espeech_tts_256k.pt",
           root / "model/f5/sft_256k/vocab.txt",
           root / "model/vocos/vocos-mel-24khz",
           device="cuda", pronunciation=pronunciation,
           accent_path=root / "model/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a") as tts:
    reading = tts.prepare("Скажи з+амок.")
    pcm = tts.synthesize(
        reading,
        reference_audio=root / "reference/my-voice/data.wav",
        reference_text=(root / "reference/my-voice/data.lab").read_text(encoding="utf-8"),
        generation=F5Generation(seed=42, speed=1.0, steps=16),
    )
    assert tts.sample_rate == 24000 and pcm and len(pcm) % 2 == 0
```

Для RL-V2 укажите в том же конструкторе `model/f5/rl_v2/espeech_tts_podcaster.pt`
и `model/f5/rl_v2/vocab.txt`.

`F5TTS(checkpoint, vocab, vocos, *, device="cuda", pronunciation=None,
accent_path=None, accent=None, logger=None)` принимает явные пути `str` или
`Path` к checkpoint и словарю, а также каталог Vocos с `config.yaml` и
`pytorch_model.bin`. `device` принимает `cuda` или `cuda:N`; перехода на CPU нет.
Если `pronunciation` не указан, используется `RussianPronunciation.f5()`.
Для `auto` и `ruaccent` нужен ровно один локальный `accent_path` или общий объект
`RussianAccent`; в других режимах оба параметра запрещены. `F5Generation` неизменяем. Для обеих моделей в API и GUI
по умолчанию `seed=42`, `speed=1.0`, `steps=16`. Диапазоны — seed 0–2147483647,
speed 0.3–2 и steps 4–64. `synthesize` принимает `cancel` типа `threading.Event`; отмена между
шагами Euler вызывает `concurrent.futures.CancelledError`. Для освобождения
ресурсов используйте `close()` или контекстный менеджер. F5 применяет конфигурацию произношения к строкам; `Reading` из
`tts.prepare()` для цели или `reference_text` позволяет избежать повторной
подготовки. Сохраняйте ручные `+`
и острые ударения. Нормализация независима: вызовите `RussianNormalizer.prepare`
только если нужно раскрыть числа или выполнить другую нормализацию. Целевой
текст и референс адаптер готовит согласованно.

## Конвертация голоса RVC

Скачайте `model.safetensors` и `model.sha256` из [W640 v1.0.0](https://huggingface.co/LumivoxAI/silero-rvc-bridge/tree/v1.0.0) в `root/bridge/` без авторизации. Сверьте хеш ниже. Лицензия CC BY-NC-SA 4.0; веса Silero и голоса поставляются отдельно.

Для сопровождающих: [проверка и публикация одобренной пары файлов W640](../llm/lumivox-ttslab/references/training.md#публикация). Для синтеза доступ на запись не нужен.

Установите доверенный пакет TTSlab с `[silero,normalize,rvc]` в uv-проект потребителя для русского Silero с конвертацией W640 на CUDA. `[rvc-index]` — необязательное дополнение для поиска FAISS. `RVC(root, device="cuda", logger=None)` всегда загружает `root/bridge/model.safetensors` и соседний `root/bridge/model.sha256`; файл digest содержит 64 шестнадцатеричных символа SHA-256. Известный ранее утверждённый артефакт имеет SHA-256 `a6dad13e1f0afb84ade58cb8a247a6c7a109e397872c7aa9ec2422d4957fa9c8`; совместимые локальные W640-артефакты могут иметь другой соответствующий digest. Из доверенного развёртывания установите модель и digest вместе с выбранным голосом и `model/silero-tts/v5_6_ru.pt`. Потребителю не нужны клон, код обучения или модели учителя.

Создайте голос через `rvc.create(voice_id=None, pitch=0, index_rate=0.0, protect=0.5, precision=Precision.AMP_FP16)`. Генератор загружается и прогревается при создании; `voice.precision` можно менять. Конвертация доступна только через `SpeechPipeline.silero()` на CUDA, с русским `xenia`, без `english_path` и при `windowed=False`. Английские/смешанные сегменты и подготовленные сегменты длительностью от 41 секунды не поддерживаются. Нет классического режима RVC, автономного `convert()`, сторонних конвертеров, PCM-контекста и экспорта исходного аудио. Если RVC установлен, GUI включает его по умолчанию и не предоставляет переключатель режима. См. [руководство по развёртыванию RVC](../llm/lumivox-ttslab/references/rvc.md).


## Потоковый синтез из фрагментов текста

`SpeechPipeline` и `SpeechStream` обеспечивают ограниченный по памяти потоковый
синтез при инкрементальной подаче текста. Установите backend и обработку текста:

```sh
uv add '/path/to/ttslab[f5,normalize,accent]'
# или: uv add '/path/to/ttslab[silero,normalize]'
```

Это отдельный API, не замена `F5TTS.synthesize` (готовый PCM целой фразы) или
`SileroTTS.synthesize` (низкоуровневые блоки). Импорт пакета не загружает runtime
моделей. Конструктор загружает и прогревает выбранный backend; отдельной команды
flush или warmup нет. Модели и референсы остаются локальными.

В `SpeechPipeline.silero(..., windowed=True)` русский сегмент может дать несколько
блоков PCM. Их `start`, `end` и `reading` одинаковы. Воспроизводите каждый блок
по порядку, учитывайте текст один раз при `audio.is_final`. Это конец сегмента,
не потока. `max_pending_audio` считает блоки, а до `commit()` доступен весь первый
сегмент. Границы текста не зависят от режима. Первый звук может быть готов раньше
ценой дополнительных вычислений; PCM не идентичен побитно. Английские и смешанные
сегменты выходят целиком. Оконная генерация доступна только без RVC; для RVC требуется `windowed=False`. Короткий сегмент может дать один блок.
По умолчанию каждый `Audio` завершает сегмент (`is_final=True`).

В обоих режимах, если на 192 символах нет подходящей пунктуации, Silero
предпочитает безопасный пробел перед «и», «а», «но» или «или» во второй половине
окна. Иначе действует прежний выбор пробела. Это эвристика, не разбор синтаксиса.

Для соседних русских повествовательных фраз с точкой `SpeechPipeline.silero()`
может учитывать предыдущий подготовленный сегмент при произношении. Ждать
продолжения не нужно. Возвращается только новая речь. Вопросы, смешанные
сегменты и фразы, для которых нельзя надёжно определить стык или уложиться
в общий лимит, синтезируются отдельно. Чтения и позиции в исходном тексте
не меняются. Этот текстовый контекст не зависит от конвертации голоса.

```python
from pathlib import Path
from lumivox_ttslab import (SpeechPipeline, SpeechStream, Audio, BusyError,
                            SynthesisError, InputTooLong, UnsupportedText)
from lumivox_ttslab.f5 import F5Generation

with SpeechPipeline.f5(
    Path("model/f5/sft_256k/espeech_tts_256k.pt"),
    Path("model/f5/sft_256k/vocab.txt"),
    Path("model/vocos/vocos-mel-24khz"),
    reference_audio=Path("reference/my-voice/data.wav"),
    reference_text=Path("reference/my-voice/data.lab").read_text(encoding="utf-8"),
    accent_path=Path("model/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a"),
    device="cuda", generation=F5Generation(),
) as pipe:
    stream = pipe.stream()
    stream.push_text("Добрый ")
    stream.push_text("день!")
    stream.end_input()
    for audio in stream:
        print(audio.start, audio.end, len(audio.pcm))
```

`SpeechPipeline.f5(checkpoint, vocab, vocos, *, reference_audio, reference_text,
pronunciation=None, accent_path=None, accent=None, device="cuda",
generation=F5Generation(), max_pending_chars=4096, max_pending_audio=2)` и
`SpeechPipeline.silero(ru_path, *, english_path=None, device="cpu",
ru_voice="xenia", en_voice="en_0", pronunciation=None, accent_path=None,
accent=None, max_pending_chars=4096, max_pending_audio=2,
voice_converter=None, windowed=False)` принимают `str` или `Path`. Установите `[f5,normalize,accent]`
или `[silero,normalize]` соответственно.
`pipe.sample_rate` доступен только для чтения. `pipe.stream(speculative=False)`
создаёт единственный активный поток. `push_text(str)` принимает произвольные
фрагменты, в том числе пробелы; сегмент готовится с учётом последующего контекста.
`end_input()` объявляет конец ввода. Пустой и состоящий только из пробелов ввод
завершается штатно. `commit()` разрешает спекулятивную генерацию;
`cancel()` отменяет поток. Оба метода идемпотентны, безопасны из любого потока и
не ждут заблокированного писателя или вывода модели. Поток можно перебирать:
каждый `Audio` содержит `pcm`, `sample_rate` и полуоткрытые смещения `start`/`end`
в исходной Python-строке, включая пробелы. Это границы сегментов, не слова.

У pipeline один слот синтеза. Создание второго потока вызывает `BusyError`, пока
предыдущая генерация не завершена или не отменена. Дочитывать PCM не обязательно.
Запись блокируется при обратном давлении: `max_pending_chars` ограничивает ввод
(минимум 64), `max_pending_audio` — число ожидающих блоков PCM (минимум 1).
Допускается один блокирующий читатель. `wait_drained()` ждёт физического
завершения рабочего потока, а не чтения PCM потребителем.
`concurrent.futures.CancelledError` сигнализирует отмену при чтении.
`pipe.close()` отменяет текущий поток и присоединяет рабочий поток; используйте
контекстный менеджер. `SpeechStream`, `Audio`, `BusyError`, `SynthesisError`,
`InputTooLong` и `UnsupportedText` также экспортируются из `lumivox_ttslab`.
`SynthesisError` — базовая ошибка выполнения;
`InputTooLong` и `UnsupportedText` описывают ошибки подготовки backend.
Слишком длинные исходные сегменты разбиваются с возвратом к границе исходного
текста; неподдерживаемое содержимое не теряется и не заменяется молча.

Для длинного ввода разделяйте запись и чтение. Вызывайте `commit()` и `cancel()`
независимо от писателя: он может ждать освобождения любой очереди. Во время
`wait_drained()` продолжайте чтение или сначала отмените поток. Хост удерживает
звук до подтверждения и отбрасывает уже выданный PCM при прерывании.

При `speculative=True` до `commit()` генерируется не более одного исходного
сегмента, даже после EOF. Обычный поток не ждёт подтверждения.
Смещения сохраняют исходный текст и могут включать
окружающие пробелы. Временных меток отдельных слов нет.

F5 работает только на CUDA и требует локальные файлы из раздела
[настройки F5](#синтез-русской-речи-с-f5-tts), референс WAV и расшифровку.
Его посимвольный словарь отвергает символы после подготовки, которых в нём нет;
цифры зависят от нормализации в русские слова. Другие языки и письменности
поддерживаются только если все подготовленные символы есть в выбранном словаре.
NormNorm, затем RUAccent применяются к целевому тексту и референсу.
Silero использует NormNorm и нативное ударение. Он направляет
ASCII-латиницу в английскую модель, кириллицу — в русскую; другие письменности
отклоняются, без подстановки или потери текста. Для английского нужна
необязательная английская модель. На один подготовленный фрагмент действует
лимит 600 символов и 60 секунд аудио суммарно по всем языкам.
Цифры и сокращения не гарантируют правильного произношения — записывайте важные
значения словами. Ни один backend не гарантирует произношение или сохранение
идентичности голоса. Проверяйте важные результаты и храните разрешённые записи
референсов локально.

## Потоковый синтез русской речи с Qwen3-TTS

Установите `uv add '/path/to/ttslab[qwen]'` (или `[silero,qwen]` для обеих моделей).
Нужны GPU NVIDIA с BF16, драйвер с поддержкой CUDA 12.8 и системный SoX.
Дополнение закрепляет Torch/torchaudio 2.10.0, faster-qwen3-tts 0.5.4, qwen-tts-hf
0.1.1.post1 и Transformers 5.15.1. Не устанавливайте рядом `qwen-tts`: совпадает
имя импортируемого пакета. Скачайте полный снимок
[Qwen3-TTS 1.7B RU Stress CF](https://huggingface.co/siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf/tree/c16b3af3db3095120efc1ebb73f6522442bcb3b1)
(Apache-2.0) вместе с `speech_tokenizer/`. Веса уже объединены. Используйте
только доверенные файлы и разрешённую запись одного диктора: моно WAV до 30 с
и дословную расшифровку UTF-8 (1–600 символов без крайних пробелов). Адаптер требует
локальный каталог весов и обрабатывает референс локально. Необязательный флаг
`HF_HUB_OFFLINE=1` управляет доступом к Hub, а не защитой голосовых данных. Создайте адаптер
до запуска рабочих потоков: загрузчик движка временно перенаправляет stdout и
может записать пути модели в журнал.

Проверьте отмену после первого блока и повторный синтез до конца:

```sh
export QWEN_MODEL=/local/model
export QWEN_AUDIO=/local/voice/data.wav
export QWEN_TEXT=/local/voice/data.lab
```

```python
import os
from contextlib import closing
from lumivox_ttslab.qwen import QwenGeneration, QwenTTS

profile = QwenGeneration(seed=42, temperature=0.9, top_k=50, top_p=1.0,
                         do_sample=True, repetition_penalty=1.05)
with QwenTTS(os.environ["QWEN_MODEL"], reference_audio=os.environ["QWEN_AUDIO"],
             reference_text=os.environ["QWEN_TEXT"], generation=profile) as tts:
    with closing(tts.synthesize("Скажи з+амок. На двери висит зам+ок.")) as stream:
        first = next(stream)
        assert tts.sample_rate == 24000 and first and len(first) % 2 == 0
    with closing(tts.synthesize("Добрый день!", generation=QwenGeneration(seed=7))) as stream:
        size = sum(map(len, stream))
        assert 0 < size <= 60 * tts.sample_rate * 2
        print(size // 2, "samples")
```

Пути — `str` или `Path`. Используйте один экземпляр на модель. Перед каждой
репликой адаптер перечитывает оба файла эталона и заново готовит голос при
изменении содержимого. По умолчанию `warmup=True` захватывает графы и полностью
синтезирует пробную реплику выбранным голосом; `False` откладывает оба действия
до первого запроса. Необязательный `logger` принимает логгер Core для одного
сообщения о результате инициализации.

Передавайте одну подготовленную строку. Сохраните оригинал у вызывающей стороны:
`+` перед русской гласной заменяется одним знаком ударения после неё. Нет выбора
языка по алфавиту и общего раскрытия чисел или сокращений. Пустая строка не даёт
блоков. `max_chars=600` (1–600) учитывает символы без крайних пробелов.
`chunk_size=4` задаёт 2, 4 или 8 кадров кодека на блок, но не гарантирует задержку.
При `non_streaming_mode=None` или `False` модель учитывает текст поэтапно, при
`True` — целиком, что может превысить лимит контекста. Оба режима выдают блоки
моно S16LE, 24 кГц. Недопустимый текст вызывает `ValueError`, некорректный звук
или обрыв по лимиту 750 кадров / 60 с — `RuntimeError`, в том числе после выдачи
части звука.

Первый `next()` новой реплики отменяет предыдущую. Используйте `closing` при
досрочном выходе и исключениях потребителя. Повторный `close()` адаптера безопасен;
закрытие ждёт только текущий блок. Продолжение прерванного генератора вызывает
`concurrent.futures.CancelledError`, новый синтез после закрытия — `RuntimeError`.

### Повторяемая генерация Qwen

`QwenGeneration` — неизменяемый профиль генерации.

Значения по умолчанию: `seed=42`, `temperature=0.9`, `top_k=50`, `top_p=1.0`,
`do_sample=True`, `repetition_penalty=1.05`. Seed — целое от 0 до 4294967295
включительно или `None` для случайного значения. Температура и штраф повтора
должны быть конечными числами больше нуля; `top_k` — целое ≥ 0 (ноль отключает
ограничение), `top_p` находится в `(0, 1]`. Передайте `generation` в `QwenTTS`
как настройку экземпляра по умолчанию или в `synthesize`, чтобы полностью
заменить настройки для этой реплики.

Seed действует на Talker и Predictor. Остальные параметры управляют только
Talker: даже при `do_sample=False` Predictor продолжает выбирать токены случайно.
После каждого блока адаптер восстанавливает состояние генератора CUDA. Не запускайте
параллельно другие операции со случайной выборкой на том же GPU. Для повтора
используйте тот же числовой seed, текст, модель, референс, настройки и окружение.
В режиме «Авто» возьмите seed из результата. Одинаковый seed не гарантирует
постоянства тембра на разных текстах.
## Синтез русской речи с Qwen VoiceDesign

Установите `uv add '/path/to/ttslab[qwen]'` и используйте отдельные локальные
веса VoiceDesign, включая `speech_tokenizer/`. `QwenVoiceDesignTTS(Path(...))`
не требует аудио или расшифровки-референса. `synthesize(text, *, instruct,
generation=...)` выдаёт один полный блок моно S16LE 24 кГц; объедините блоки,
если нужен единый буфер. `synthesize_batch(...)` возвращает упорядоченный
список полных блоков; поддерживает распространение одной строки или пары по
индексу. Общая точка входа для [настройки, исполняемых примеров, пакетирования
и вариантов инструкций](../llm/lumivox-ttslab/references/qwen.md#qwen-voicedesign-complete-russian-speech-without-a-reference).
Передавайте от 1 до 32 непустых пар. На RTX 5070 Ti с 16 ГБ начните с 8–16
коротких фраз. Длинные записи могут исчерпать память. Сохраняйте seed, порядок
и границы пакетов: перегруппировка меняет звук. Описание не гарантирует нужный голос.

## Нормализация русского текста

Установите `uv add '/path/to/ttslab[normalize]'`. Дополнение использует
[NormNorm 0.2.1](https://github.com/usunrise88/NormNorm) — wheel с GitHub для
Linux x86_64 и glibc 2.34 или новее. Веса модели не
нужны и не скачиваются. Нормализатор оставляет восстановление
контекстной ё отдельному этапу ударения. Оба этапа выключены, пока вы явно их
не вызовете.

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

Неизменяемый `NormalizedText` хранит точные строки `.original` и
`.normalized`. Ручная разметка ударений сохраняется. Произношение `C++` не
гарантируется. Проверяйте единицы измерения, адреса и падежи; при необходимости
записывайте важные значения словами.

Переиспользуйте нормализатор. Для `[normalize,accent]` задайте `RUACCENT_DIR`,
как описано ниже. Передайте результат целиком, чтобы сохранить оригинал:

```python
import os
from lumivox_ttslab.normalization import RussianNormalizer
from lumivox_ttslab.accent import RussianAccent

normalized = RussianNormalizer().prepare("В душе температура +5 °C.")
accented = RussianAccent(os.environ["RUACCENT_DIR"]).prepare(normalized)
assert accented.original == normalized.original
print(normalized.original, "→", normalized.normalized, "→", accented.marked)
```

Чтобы обойти нормализацию, передайте акцентуации исходную строку; чтобы обойти
акцентуацию, передайте Silero нормализованную строку и оставьте его встроенную
разметку ударений, ё и омографов включённой. Для их отключения передайте Silero
итоговый `AccentedText`. Для Qwen передайте `.normalized` либо исходную строку;
не применяйте внешнюю акцентуацию и не передавайте внешние знаки ударения.
Интерфейс может показать каждый этап без загрузки TTS: см. раздел
[сравнения в браузере](development.md#прослушивание).

## Подготовка русского произношения

`RussianPronunciation` применяет выборочные исправления произношения независимо
от раскрытия чисел и другой нормализации. Правила только добавляют знак ударения
перед гласной или `ё`, сохраняют буквы и регистр, не выводят морфологию и не
разрешают контекстное `е/ё`. Явные `+`, комбинируемое ударение и написанная `ё`
важнее пользовательских, доменных и системных правил. Сначала учитывается уровень
(пользовательский, доменный, системный), затем выбирается самое левое совпадение,
при равной начальной позиции — самое длинное, затем порядок объявления. Узкие системные правила
исправляют `сколько и все` только перед реальным окончанием или тире и `всё равно`;
глобальной замены `все` или `равно` нет.

```python
from lumivox_ttslab import RussianPronunciation, PronunciationRule

config = RussianPronunciation(
    stress="auto", rules=True,
    user=(PronunciationRule("имя", "и+мя"),),
)
without_system_rules = config.set(rules=False)
assert config.rules and not without_system_rules.rules
```

`RussianPronunciation`, `PronunciationRule` и `Reading` экспортируются из
`lumivox_ttslab`. `RussianPronunciation(*, stress="auto"|"none"|"ruaccent",
rules=True, user=(), domain=())` — неизменяемая конфигурация. `.set(**changes)` возвращает
новую, а `rules` включает и отключает только системные правила. Каждый словарь —
кортеж `PronunciationRule(pattern, replacement, regex=False)`: литерал совпадает
со словом или фразой, regex поддерживает обратные ссылки, оба варианта не
чувствительны к регистру. Компиляция правил не загружает файлы модели.
Рекомендации: `RussianPronunciation.silero()` (`auto`, правила включены),
`.f5()` (`ruaccent`, правила включены), `.qwen()` (`auto`, правила выключены).

Silero поддерживает `auto`, `none` и `ruaccent`; `none` отключает нативные ударения
и обработку ё. F5 поддерживает `auto`, `none` и `ruaccent`; `auto` и `ruaccent`
используют RUAccent Small, а `none` пропускает его. Qwen принимает только `auto`
с выключенными правилами и отвергает собственные правила или внешнее ударение.
Не запускайте два полных акцентатора. Установите `[accent]` и передайте локальный
`accent_path` либо общий объект `RussianAccent` для `ruaccent` у Silero или
`auto`/`ruaccent` у F5; передавайте ровно один, при неиспользуемом режиме оба
параметра запрещены.

Если не указать `pronunciation=` в конструкторе модели или фабрике
`SpeechPipeline.silero()` / `.f5()`, используется рекомендация движка; его также
принимает `QwenTTS`. Низкоуровневый адаптер `prepare(text)` возвращает
`Reading(original, text, corrections)`; например, `reading = tts.prepare("Это имя.")`
применяет заданные правила. Синтез принимает строку (подготовит её по
конфигурации) или `Reading` (уже подготовлен; повторная обработка обходится).
Silero также принимает старый `AccentedText`. F5 одинаково готовит целевой текст
и расшифровку референса. Сохраняйте `Reading.original` для отображения и исходных
смещений; модели передаётся подготовленная строка. У сегмента pipeline фактическое
чтение доступно через `Audio.reading`; расшифровка референса не журналируется.

`RussianAccent` остаётся доступен отдельно, если приложению нужен прямой вывод
RUAccent. Установите `[accent]` и один раз получите доверенный локальный снимок
Small вне библиотеки; переиспользуйте CPU-экземпляр. Команду получения см. в
[инструкции](../llm/lumivox-ttslab/references/preparation.md#prepare-russian-pronunciation).
`AccentedText` хранит точный
`.original`, а `.marked` ставит `+` перед ударной гласной и восстанавливает ё.
Ручные `+` и острые ударения сохраняются. Проверяйте важные чтения и слушайте:
верная метка не гарантирует правильного произношения.

## Синтез с локальными весами Silero

Скачайте файлы upstream самостоятельно и задайте `SILERO_RU` и `SILERO_EN`
со значениями локальных путей. Русский файл обязателен; английский при наличии
загружается сразу. SHA-256 проверяется при загрузке, поэтому
принимаются только эти закреплённые файлы:

| Голос | Файл upstream | SHA-256 |
|---|---|---|
| Русский | `https://models.silero.ai/models/tts/ru/v5_6_ru.pt` | `04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e` |
| Английский | `https://models.silero.ai/models/tts/en/v3_en.pt` | `02b71034d9f13bc4001195017bac9db1c6bb6115e03fea52983e8abcff13b665` |

Пример, если обе переменные окружения указывают на эти файлы:

```python
import os
from pathlib import Path

from lumivox_ttslab.silero import SileroTTS
from lumivox_ttslab import write_wav

with SileroTTS(Path(os.environ["SILERO_RU"]), english_path=Path(os.environ["SILERO_EN"]),
               device="cuda", warmup=True) as tts:
    pcm = b"".join(tts.synthesize("Привет! Hello!", ru_voice="aidar", en_voice="en_7"))
    write_wav("speech.wav", pcm, sample_rate=tts.sample_rate)
```

Выбор голоса действует на один вызов и не перезагружает веса. В модуле
`lumivox_ttslab.silero` список `RU_VOICES` содержит `aidar`, `baya`, `kseniya`,
`xenia`, `eugene`, а `EN_VOICES` — от `en_0` до `en_117`. Неизвестный голос
или `random` вызывает `ValueError` при итерации. Прогреваются голоса по умолчанию.

Без GPU используйте `device="cpu"` (по умолчанию). Для `"cuda"` и `"cuda:0"`
нужны PyTorch с CUDA и совместимый драйвер NVIDIA. Автоперехода на CPU нет.
Создайте экземпляр до начала диалога. Конструктор прогревает каждую загруженную
модель короткими репликами, если не задано `warmup=False`. Выход из `with` или
повторно безопасный `close()` дожидается текущего вызова и освобождает веса,
но не общий кеш и контекст CUDA. Дальнейший синтез вызовет `RuntimeError`;
для повторной загрузки создайте новый экземпляр.
Синтез блокирующий, по одному вызову модели на экземпляр. Один фрагмент —
целый отрезок русской речи (по умолчанию `xenia`) или латиницы ASCII (`en_0`), моно S16LE,
24 кГц. Пустой ввод не даёт звука. Лимиты: по умолчанию 600 символов без
крайних пробелов, до 60 секунд на запрос. Если английский файл не задан или
отсутствует, текст не поддерживается или передана только `ё`, прозвучит русское
уведомление. Неверный хеш вызывает `ValueError`.

Ударения, ё и омографы обрабатываются автоматически, возможны ошибки. Для
английского аналогичного переключателя нет. Транслитерации и общего раскрытия
сокращений нет. Без распознаваемых слов цифры читаются по одной по-русски;
внутри текста числа нужно раскрывать заранее, иначе они пропадут. Веса не
включены в пакет и не скачиваются автоматически. Лицензия моделей — CC BY-NC-SA 4.0;
ознакомьтесь с ней перед использованием. Лицензия пакета на модели не распространяется:
[репозиторий Silero Models](https://github.com/snakers4/silero-models).
