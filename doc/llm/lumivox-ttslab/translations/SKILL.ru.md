---
name: lumivox-ttslab
description: Установка lumivox-ttslab, потоковый синтез из инкрементального текста через SpeechPipeline с локальным Silero или F5, нормализация русского текста с NormNorm, расстановка ударений с RUAccent, потоковый синтез русской речи с Qwen3-TTS, синтез с Silero или F5, измерение громкости готового PCM или запись WAV на Python. Не для распознавания речи или воспроизведения на устройстве.
---

# TTSlab

В Linux с Python 3.13 или 3.14 установите клон и дополнение для CPU и CUDA в uv-проекте потребителя:

```sh
uv add '/path/to/ttslab[silero]'
```

## Синтез русской речи с F5-TTS

Установите `uv add '/path/to/ttslab[f5,normalize,accent]'`, чтобы использовать F5
с теми же необязательными этапами подготовки текста, что и GUI. F5-TTS требует GPU NVIDIA с
PyTorch для CUDA и совместимым драйвером. Дополнение `[f5]` закрепляет Torch и
torchaudio 2.10.0, Vocos 0.1.0 и устанавливает soundfile с NumPy. Явно укажите
локальные checkpoint, словарь и каталог Vocos; адаптер не скачивает веса. Выберите SFT-256K из
[ESpeech-TTS-1_SFT-256K](https://huggingface.co/ESpeech/ESpeech-TTS-1_SFT-256K/tree/2bd8087e9b7e3a89e7b546e2fb1893f2f0ba137c)
(Apache-2.0) или RL-V2 из
[ESpeech-TTS-1_RL-V2](https://huggingface.co/ESpeech/ESpeech-TTS-1_RL-V2/tree/f582b6e5897fe8a5835059405a8439d13bdf7684)
(Apache-2.0). Их словари побайтно совпадают. В корне данных разместите:

```text
model/f5/sft_256k/espeech_tts_256k.pt
model/f5/sft_256k/vocab.txt
model/f5/rl_v2/espeech_tts_podcaster.pt
model/f5/rl_v2/vocab.txt
model/vocos/vocos-mel-24khz/config.yaml
model/vocos/vocos-mel-24khz/pytorch_model.bin
```

Ревизия upstream SFT-256K — `2bd8087e9b7e3a89e7b546e2fb1893f2f0ba137c`;
SHA-256 checkpoint — `8a615f95dfc731f31c5d1431b1918c6dee98568cf3bd66cf5fe567ada9b440f3`.
Локальное имя RL-V2 отличается от upstream `espeech_tts_rlv2.pt`; его SHA-256 —
`2422df03cd4e939411edae06ab063b89340f70a6dee8cdeab812c4add1bdaa6c`.
SHA-256 обоих словарей —
`2a05f992e00af9b0bd3800a8d23e78d520dbd705284ed2eedb5f4bd29398fa3c`.
SHA-256 конфигурации Vocos — `da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc`,
весов — `97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a`.
Проверьте условия upstream модели и вокодера. Веса и референсы не включены.

Используйте разрешённые локальные моно WAV одного диктора и дословную UTF-8
расшифровку в `reference/<id>/data.wav` и `reference/<id>/data.lab` (не более
12 секунд аудио). Храните эти файлы локально. `F5TTS.synthesize` блокируется до
готовности целой фразы и возвращает готовый моно PCM S16LE, 24 кГц; это не
потоковый синтез. Целевой текст ограничен 600 символами без крайних пробелов,
расчётная суммарная длительность референса и результата — не более 30 секунд. API не подготавливает текст: передавайте итоговую
обработанную строку и сохраняйте исходное написание у вызывающей стороны.
Ручные знаки ударения `+` поддерживаются.

```python
from pathlib import Path
from lumivox_ttslab.f5 import F5Generation, F5TTS
from lumivox_ttslab.accent import RussianAccent
from lumivox_ttslab.normalization import RussianNormalizer

root = Path("/local/data")
normalizer = RussianNormalizer()
accent = RussianAccent(root / "model/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a")
def prepare(text: str) -> str:
    return accent.prepare(normalizer.prepare(text)).marked
with F5TTS(root / "model/f5/sft_256k/espeech_tts_256k.pt",
           root / "model/f5/sft_256k/vocab.txt",
           root / "model/vocos/vocos-mel-24khz", device="cuda") as tts:
    pcm = tts.synthesize(
        prepare("Скажи з+амок."),
        reference_audio=root / "reference/my-voice/data.wav",
        reference_text=prepare((root / "reference/my-voice/data.lab").read_text(encoding="utf-8")),
        generation=F5Generation(seed=42, speed=1.0, steps=16),
    )
    assert tts.sample_rate == 24000 and pcm and len(pcm) % 2 == 0
```

Для RL-V2 замените пути на `model/f5/rl_v2/espeech_tts_podcaster.pt` и
`model/f5/rl_v2/vocab.txt`.

`F5TTS(checkpoint, vocab, vocos, *, device="cuda", logger=None)` принимает
пути `str` или `Path` к checkpoint и словарю, а также каталог Vocos с
`config.yaml` и `pytorch_model.bin`. `device` — `cuda` или `cuda:N`; перехода на CPU нет. Неизменяемый `F5Generation`:
для обеих моделей в API и GUI по умолчанию seed 42, speed 1.0 и 16 шагов;
диапазоны — seed 0–2147483647, speed 0.3–2 и steps 4–64. При переключении «Модель F5»
между «SFT-256K» (по умолчанию) и «RL-V2» выбранное число шагов сохраняется.
`synthesize` принимает `cancel: threading.Event | None`; отмена между шагами
Euler вызывает `concurrent.futures.CancelledError`. Для освобождения ресурсов
используйте `close()` или контекстный менеджер. Для подготовки текста установите
`[normalize,accent]`, для целевого текста и расшифровки референса отдельно
вызовите `RussianNormalizer.prepare`, затем `RussianAccent.prepare`; передайте
в F5 соответствующую строку `.marked` и сохраните `.original` отдельно. GUI
включает оба
этапа по умолчанию для целевого текста и референса, с отдельными переключателями;
Python API не запускает обработку автоматически.

## Потоковый синтез из фрагментов текста

Установите `uv add '/path/to/ttslab[f5,normalize,accent]'` для F5 или
`uv add '/path/to/ttslab[silero,normalize]'` для Silero. Этот API отдельный от
существующих вызовов `F5TTS.synthesize` и `SileroTTS.synthesize`. Импорт
`lumivox_ttslab` не загружает runtime моделей. Конструктор pipeline загружает и
прогревает backend; отдельной команды flush или warmup нет.

```python
from pathlib import Path
from lumivox_ttslab import SpeechPipeline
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
accent_path, device="cuda", generation=F5Generation(),
max_pending_chars=4096, max_pending_audio=2)` и
`SpeechPipeline.silero(ru_path, *, english_path=None, device="cpu",
ru_voice="xenia", en_voice="en_0", max_pending_chars=4096,
max_pending_audio=2)` принимают `str | Path`. `pipe.sample_rate` доступен только
для чтения. `pipe.stream(speculative=False)` создаёт единственный поток.
`push_text(str)` принимает произвольные фрагменты; подготовка ждёт достаточного
правого контекста. `end_input()` обозначает EOF; пустой или пробельный ввод —
штатный EOF. `commit()` разрешает спекулятивную генерацию, `cancel()` отменяет
поток. Оба метода идемпотентны и безопасны из любого потока; они не ждут
заблокированного писателя или вывода модели. Перебирайте поток, чтобы получать
`Audio` с готовым моно S16LE `pcm`, `sample_rate` и полуоткрытыми смещениями
`start`/`end` в исходной Python-строке, включая пробелы. Это смещения сегмента,
не времени отдельных слов.

Слот синтеза один. Второй поток вызывает `BusyError`, пока предыдущий вывод
модели не завершён или не отменён. Дочитывать PCM не обязательно. Очередь одного блокирующего
писателя ограничена `max_pending_chars` (минимум 64); выход ограничен
`max_pending_audio` сегментами (минимум 1). Допускается один блокирующий
читатель. `wait_drained()` ждёт физического завершения рабочего потока, а не
чтения PCM. Отмена итерации вызывает `concurrent.futures.CancelledError`.
`pipe.close()` отменяет активный поток и присоединяет рабочий; используйте
контекстный менеджер. `SynthesisError` — базовая ошибка выполнения;
`InputTooLong` и `UnsupportedText` описывают ошибки подготовки. Слишком длинные
сегменты возвращаются к границе исходного текста; неподдерживаемый текст не
подменяется и не теряется.

Для длинного ввода разделяйте запись и чтение. Вызывайте `commit()` и `cancel()`
независимо от писателя: он может ждать освобождения любой очереди. Во время
`wait_drained()` продолжайте чтение или сначала отмените поток. Хост удерживает
звук до подтверждения и отбрасывает уже выданный PCM при прерывании.

При `speculative=True` до `commit()` генерируется максимум один исходный сегмент,
в том числе после EOF. `F5Generation` импортируется из `lumivox_ttslab.f5`.
F5 работает только на CUDA; символьный словарь отвергает подготовленные символы,
которых в нём нет (без подстановки unknown-токена). Цифры зависят от нормализации
в русские слова. Другие языки и письменности поддерживаются, только если все
подготовленные символы есть в выбранном словаре. NormNorm, затем RUAccent применяются
к целевому тексту и референсу. Silero использует NormNorm и нативное ударение.
Он направляет фрагменты ASCII-латиницы в
английскую модель, кириллицы — в русскую; другие письменности отвергаются.
Для английского нужна необязательная модель. Ограничения: 600 подготовленных
символов и 60 секунд аудио на сегмент суммарно по всем языкам, включая
расширение нормализации. Ни один backend не гарантирует произношение или
идентичность голоса; храните разрешённые референсы локально и проверяйте
критически важную речь.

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

## Повторяемая генерация Qwen

`QwenGeneration` неизменяем. Значения по умолчанию: `seed=42`, `temperature=0.9`,
`top_k=50`, `top_p=1.0`, `do_sample=True`, `repetition_penalty=1.05`.
Передайте объект в `QwenTTS(..., generation=...)` как настройку экземпляра по
умолчанию или в `tts.synthesize(text, generation=...)` для полной замены настроек
одной реплики. `seed` — целое от 0 до 4294967295 включительно или `None` для
случайного значения; температура и штраф повтора — конечные числа >0; `top_k` —
целое ≥0 (`0` отключает ограничение), `0 < top_p <= 1`.

Seed действует на Talker и Predictor. Остальные параметры управляют только
Talker: даже при `do_sample=False` Predictor продолжает выбирать токены случайно.
После каждого блока адаптер восстанавливает состояние генератора CUDA. Не запускайте
параллельно другие операции со случайной выборкой на том же GPU. Для повтора
используйте тот же числовой seed, текст, модель, референс, настройки и окружение.
В режиме «Авто» возьмите seed из результата. Одинаковый seed не гарантирует
постоянства тембра на разных текстах.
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

## Нормализация русского текста

Установите `uv add '/path/to/ttslab[normalize]'`. Используется
[NormNorm 0.2.1](https://github.com/usunrise88/NormNorm), GitHub wheel для Linux
x86_64 с glibc 2.34+. Веса не требуются и не скачиваются.
Контекстную ё восстанавливает только
отдельный этап акцентуации. Оба этапа отключены по умолчанию.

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

`NormalizedText` неизменяем и хранит точные `.original` и `.normalized`, включая
ручные знаки ударения. Переиспользуйте нормализатор. Проверяйте единицы измерения,
адреса и падежи. `C++` остаётся без изменений, произношение не гарантируется.
С `[normalize,accent]` загрузите `accent`, как описано ниже, и вызовите
`accent.prepare(result)`, чтобы сохранить исходный текст. Передайте итоговый
`AccentedText` в Silero для отключения встроенной разметки ударений, ё и омографов.
Чтобы обойти один из этапов, передайте исходную строку в акцентуацию или
`result.normalized` в Silero. Для Qwen используйте строку без внешней разметки
ударений, не `AccentedText`.

## Подготовка русского произношения

Используйте локальный [RUAccent Small](https://huggingface.co/ruaccent/accentuator-v2)
(MIT) без синтезатора. Один раз скачайте доверенный снимок вне библиотеки:

```sh
uv add '/path/to/ttslab[accent]'
export RUACCENT_DIR=/path/to/local/ruaccent/570b67d7dd5f76feeccaee992aada4b3cd7aac3a
uvx --from huggingface_hub hf download ruaccent/accentuator-v2 \
  --revision 570b67d7dd5f76feeccaee992aada4b3cd7aac3a --local-dir "$RUACCENT_DIR" \
  --include 'homograph_small/*' 'stress_small/*' stress_patch.json.gz
```

Переиспользуйте один экземпляр на CPU (по умолчанию `threads=4`, число положительное;
необязательный `logger=`). При отсутствии каталогов модели будет локальная ошибка.
Сначала раскройте числа и сокращения.

```python
import os
from lumivox_ttslab.accent import RussianAccent

accent = RussianAccent(os.environ["RUACCENT_DIR"])
prepared = accent.prepare("Пока я в душе, выключи чайник.")
assert "д+уше" in prepared.marked and "душе" in prepared.original
```

`AccentedText` сохраняет точный оригинал. В `.marked` восстановлена ё, перед
ударной гласной стоит `+`. Ручная разметка `+` и комбинируемым знаком ударения
имеет приоритет. Для Silero установите `[accent,silero]`, задайте `SILERO_RU`,
как описано ниже, и передайте объект, а не `.marked`, чтобы отключить встроенную
расстановку ударений, ё и разрешение омографов в русском тексте:

```python
from lumivox_ttslab.silero import SileroTTS

with SileroTTS(os.environ["SILERO_RU"]) as tts:
    assert next(tts.synthesize(prepared))
```

Знаки ударения учитываются в лимите символов. Для обхода внешней обработки передайте
исходную строку. Для поддерживаемой модели Qwen передайте `.marked`: адаптер
преобразует `+` в комбинируемое ударение. Не рассчитывайте на поддержку `+` другими
движками. Сначала проверьте разметку, потом прослушайте: верная метка не гарантирует
правильного произношения.

## Синтез с локальными весами Silero

Задайте `SILERO_RU` и `SILERO_EN` как локальные пути к моделям. Русская модель
обязательна; английская при наличии загружается в конструкторе.
Каждый файл проверяется до загрузки; несовпадение SHA-256 вызывает `ValueError`:

- Русский `v5_6_ru.pt`: `04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e`
- Английский `v3_en.pt`: `02b71034d9f13bc4001195017bac9db1c6bb6115e03fea52983e8abcff13b665`

Файлы upstream: <https://models.silero.ai/models/tts/ru/v5_6_ru.pt> и <https://models.silero.ai/models/tts/en/v3_en.pt>.
Файлы не включены в пакет и не скачиваются автоматически. Пример:

```python
import os
from pathlib import Path

from lumivox_ttslab import write_wav
from lumivox_ttslab.silero import SileroTTS

with SileroTTS(Path(os.environ["SILERO_RU"]), english_path=Path(os.environ["SILERO_EN"]),
               device="cuda", warmup=True) as tts:
    pcm = b"".join(tts.synthesize("Привет! Hello!"))
    write_wav("speech.wav", pcm, sample_rate=tts.sample_rate)
```

Проверьте `speech.wav` через `wave.open`: один канал, два байта на отсчёт,
24000 Гц и ненулевое число кадров. Для одной записи WAV не нужны `[silero]` и модели.

Без GPU используйте `device="cpu"` (по умолчанию). Для `"cuda"` или `"cuda:N"`
нужны Torch с CUDA и совместимый драйвер NVIDIA; автоперехода на CPU нет.
Используйте один экземпляр для всех реплик. Пути — строки или `Path`; в
`logger=None` можно передать логгер Core для одного сообщения об инициализации.
По умолчанию конструктор делает три пробных вызова каждой загруженной модели.
`warmup=False` отключает пробы, но не загрузку. Выход из `with` или вызов
`close()` (можно повторять) дожидается текущего вызова и освобождает веса,
но не контекст и общий кеш CUDA. Дальнейший синтез вызовет `RuntimeError`;
для повторной загрузки создайте новый экземпляр. `synthesize(text, ru_voice="xenia", en_voice="en_0")` —
блокирующий итератор, вызовы модели на одном экземпляре последовательны.
Именованные параметры голосов можно менять на каждый запрос без перезагрузки
весов. В `lumivox_ttslab.silero` есть `RU_VOICES` (`aidar`, `baya`, `kseniya`,
`xenia`, `eugene`) и `EN_VOICES` (от `en_0` до `en_117`). Неизвестное имя,
включая `random`, вызывает `ValueError` при итерации. Прогреваются только голоса
по умолчанию. Каждый фрагмент моно S16LE, 24 кГц — целый отрезок русской речи или
латиницы ASCII, без потокового синтеза внутри отрезка. Пустой ввод не
даёт звука. Превышение `max_chars` без крайних пробелов или 60 с аудио вызывает
`ValueError`. Если английский файл не задан или отсутствует, текст не поддерживается
или передана только `ё`, прозвучит русское уведомление. Без распознаваемых слов
десятичные цифры читаются по одной по-русски. В тексте раскрывайте числа заранее,
иначе они пропадут. Общего раскрытия сокращений и транслитерации нет. Ударения,
ё и омографы обрабатываются автоматически, возможны ошибки; для английского
аналогичного переключателя нет.
На модели распространяется CC BY-NC-SA 4.0 Silero Models, а не Apache-2.0
этого пакета: <https://github.com/snakers4/silero-models>.

## Сравнение локальных запусков в браузере

В клоне TTSlab (не в установленном wheel) запустите
`just gui --data /path/to/data` (just 1.54+) или
`uv run --extra silero --extra qwen --extra f5 --extra normalize --extra accent --with onnxruntime-gpu==1.25.1 python -m tools.tts_gui --data /path/to/data` и откройте
`http://127.0.0.1:8080` (порт меняет `--port`). Вне workspace Lumivox уберите
ONNX `--with`. Оставьте группу dev для NiceGUI, tomli-w и измерения громкости.
Для семафоров POSIX NiceGUI нужна запись в `/dev/shm`.
Нажмите Ctrl+C один раз: инструмент отменит задание, дождётся текущего вызова модели или блока и выгрузит веса.
«Нормализовать текст» доступно для всех движков, «Расставлять ударения и ё» — для Silero и F5.
Для F5 оба этапа по умолчанию включены, для остальных выключены. Выбор запоминается отдельно
для каждого движка на странице. F5 и Qwen вытесняют друг друга из памяти при загрузке.
Нажмите «Обновить предпросмотр», чтобы увидеть «Исходный»,
«Нормализованный» и «С ударениями» без загрузки TTS или создания звука/истории;
работают только включённые этапы. При отсутствии зависимости или артефактов
появляется ошибка без обходного режима. Генерация и повтор используют те же
этапы, фиксируя эффективный вход. Qwen получает нормализованный текст, но не
внешние знаки ударения.
Положите закреплённые веса в `model/silero/`
под корнем данных или укажите серверные пути в разделе «Технические настройки».
Там же выберите CPU (по умолчанию) или доступный GPU с CUDA. Оба списка голосов
всегда на основной панели. Английский файл необязателен. Для добавления примеров измените
`tools/tts_gui/phrases.toml` (`[[phrases]]` с уникальным `name` и непустым `text`)
и перезапустите инструмент. Дважды нажмите «Создать», проверьте повторное
использование модели и закрепите A и B. Слушайте клавишами A/B вне полей ввода
или кнопкой «A → B». Если браузер блокирует запуск, используйте плеер.
Выравнивание только ослабляет измеримые закреплённые записи при прослушивании.
Скачайте WAV и TOML отдельно, проверьте совпадение имён без расширений, исходные
отсчёты, текст и настройки. TOML содержит локальные пути. Локальный инструмент
для одного пользователя хранит в памяти 12 общих для вкладок записей, удаляя
старейшую незакреплённую первой.

Модели загружаются по запросу. Для Silero на CPU не нужны CUDA и файлы Qwen/F5.
Выберите F5, «Референс F5» и «Устройство F5», затем настройте seed, скорость и
число шагов. «Повторить» использует сохранённый профиль; проверьте настройки в TOML.
F5 проверяет отмену между шагами Эйлера. Для повтора сохраните те же файлы;
после смены движка возможны небольшие численные расхождения.
Выполните требования Qwen выше. Выберите Qwen, укажите каталог весов в разделе
«Технические настройки Qwen» и выберите `reference/<id>/data.wav` + `data.lab`
(по умолчанию `yuliya_gorokhova_v2_short`; для новых каталогов обновите страницу).
Выберите 2/4/8 кадров кодека (по умолчанию 4); «Весь текст сразу» переключает
пошаговую подачу (`None`) на подачу целиком. В обоих режимах PCM приходит блоками,
плеер ждёт завершения. Смена настроек, отмена и отключение отбрасывают ожидаемый
результат на границе блока (для Silero — вызова). Загрузка другой конфигурации Qwen
заменяет предыдущую. Закрепите по записи каждого движка. Проверьте в TOML имя
референса без аудио и расшифровки, `first_pcm_s` до первых непустых байтов на CPU,
`synthesis_s` до исчерпания потока и `rtf` = время синтеза / длительность аудио.
Замеры исключают подготовку и воспроизведение.

## Слепое прослушивание Parity (только из клона)

Для готового локального набора выполните `python .agent/research/parity_ab.py DIRECTORY`
из клона и откройте `http://127.0.0.1:18761/`. Модель не загружается.
Переслушивайте пару или отдельный вариант, выбирайте по интонации, меняйте ответы
до раскрытия результатов. В 12 парах ICL и X-Vector порядок случайный и сбалансированный,
громкость выровнена, текст и seed внутри пары совпадают. Для продолжения используйте
тот же каталог; ответы — в `answers.json`. Не публикуйте сервер, ключ, записи и ответы.

Для нового набора нужны окружение Qwen выше и строго закреплённые файлы проекта:
точный снимок в `ROOT/model/qwen3-tts/qwen3-tts-12hz-1.7b-ru-stress-cf/c16b3af3db3095120efc1ebb73f6522442bcb3b1`
и исходные `ROOT/reference/yuliya_gorokhova_v2_short/{data.wav,data.lab}`.
Выполните `uv run --extra qwen python .agent/research/parity_render.py --data ROOT`
(в workspace Lumivox добавьте `--with onnxruntime-gpu==1.25.1` перед `python`).
Дождитесь всех пар и запустите сервер для напечатанного каталога в `ROOT/study`.

## Запись PCM в WAV

`write_wav(path, pcm, sample_rate=...)` записывает готовый монофонический PCM
S16LE (`bytes`) в WAV без сжатия и перезаписывает файл. Частота не меняется,
звук не воспроизводится. Нечётное число байтов и недопустимая частота вызывают
`ValueError` до открытия файла; при превышении размера RIFF — `OverflowError`.
