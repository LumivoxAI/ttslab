# Train the Silero → RVC adapter

For retraining only. To use an existing adapter, install its two deployment files instead. This trains a shared W640 network on synthetic Russian xenia speech, not a new RVC voice. The generator is never fine-tuned.

Use a TTSlab checkout (not a wheel), Linux x86-64, Python 3.13 or 3.14, `uv`, `just`, and a CUDA GPU compatible with Torch 2.10. Allow tens of GB of working space. The first setup needs network access and permission to use the models. No other Lumivox checkout, previous run, recordings or teacher installation is needed. From the checkout:

```bash
cd recipes/silero-rvc
# Optional: export DATA_ROOT=/absolute/path/to/data
just setup
just smoke
```

Keep the same `DATA_ROOT` throughout; it defaults to `data` beside the checkout. Setup looks for `model/silero-tts/v5_6_ru.pt` under `DATA_ROOT`. Setup creates `.venv` from the recipe lock, copies matching local weights or downloads and verifies Silero v5_6_ru, ContentVec, RMVPE and the Masha and Elena evaluation generators. The text partitions are bundled. Smoke runs alignment checks, real capture, two reduced training stages and evaluation under `run-smoke`. This is not a quality result and cannot be exported.

```bash
just prepare
just train
just evaluate
just listen
```

`prepare` captures states and teacher targets in reusable shards. `train` starts with 9,216 examples, then mixes the remaining examples with replay and compares raw and exponentially averaged weights on development data. The full split has 22,016 training texts. Work lives in `$DATA_ROOT/research/ttslab/silero-rvc-training/run`. `evaluate` packages `final/bridge.pt` under `review/bridge`, records feature cosine similarity, voicing error and voiced pitch MAE in `review/scores.json`, and renders blind pairs with matched noise and loudness. These are whole utterances, not a streaming or latency test.

Open <http://127.0.0.1:18774/> (`just listen 18775` changes the port). Ask the listener to judge diction, endings and timbre before inspecting `review/key.json`: 0 means the teacher is A, 1 means B. Votes are in `review/answers.json`. Stop with Ctrl+C. Do not overwrite a live review. Archive the review directory before evaluating changed weights. Obtain listening approval before deployment; tensor scores alone are insufficient.

```bash
just export
just clean
```

Export installs the evaluated `model.safetensors` and `model.sha256` together under `$DATA_ROOT/model/rvc/bridge/`. It refuses different installed weights: back up the entire existing bridge directory outside the training tree first. Keep both files together and install trusted runtime Silero and voice weights separately. Verify Russian synthesis with the installed pair. The digest checks integrity, not origin. Clean removes the private training tree (including votes, checkpoints and downloaded models) and recipe environment, not the deployment, shared models or the global uv cache. Copy any evidence you need first.

## Publication

From `recipes/silero-rvc` in a TTSlab checkout, use `just publish v1.0.0 --dry-run` with uv, just and the installed pair under `$DATA_ROOT/model/rvc/bridge` (default: `data` beside the checkout). No training environment needed. This checks the pinned weights, digest, card and bundled CC BY-NC-SA 4.0 text without Hub writes. Only the approved export is accepted, not arbitrary retraining results.

For an authorized public release only, sign in with `hf auth login` as a LumivoxAI member with model creation and write access, then run `just publish v1.0.0`. It uploads only the pair, card and license to `LumivoxAI/silero-rvc-bridge`, verifies anonymous downloads before tagging and prints the commit. Rerunning verifies an existing tag without moving it. Never send tokens in chat.

## RU

### Публикация

В `recipes/silero-rvc` из клона TTSlab выполните `just publish v1.0.0 --dry-run`. Нужны uv, just и установленная пара в `$DATA_ROOT/model/rvc/bridge` (по умолчанию `data` рядом с клоном). Среда обучения не нужна. Команда проверяет закреплённые веса, digest, карточку и приложенный текст CC BY-NC-SA 4.0 без записи на Hub. Принимается только одобренный экспорт, не произвольный результат переобучения.

Только для согласованного публичного релиза: войдите через `hf auth login` как участник LumivoxAI с правом создавать и записывать модели, затем выполните `just publish v1.0.0`. Команда загружает только пару файлов, карточку и лицензию в `LumivoxAI/silero-rvc-bridge`, проверяет анонимное скачивание до создания тега и выводит коммит. Повторный запуск проверяет существующий тег без переноса. Не отправляйте токены в чат.

### Обучение

Для обычного синтеза обучение не нужно. Здесь обучается общий адаптер W640 на синтетической речи xenia, а не новый голос RVC. Веса генераторов не меняются.

Нужен исходный репозиторий TTSlab, а не wheel, Linux x86-64, Python 3.13 или 3.14, `uv`, `just`, видеокарта CUDA под Torch 2.10 и десятки ГБ свободного места. Для первого запуска нужны сеть и право использовать модели. Другие репозитории Lumivox, предыдущие эксперименты, свои записи и установленные учителя не требуются. Из корня TTSlab:

```bash
cd recipes/silero-rvc
# Необязательно: export DATA_ROOT=/абсолютный/путь/к/data
just setup
just smoke
```

По умолчанию `data` лежит рядом с каталогом TTSlab. Не меняй `DATA_ROOT` между командами. `setup` ищет `model/silero-tts/v5_6_ru.pt` в `DATA_ROOT`, создаёт `.venv` по отдельному lock-файлу, копирует подходящие локальные веса или скачивает и проверяет Silero v5_6_ru, ContentVec, RMVPE и генераторы Маши и Елены для сравнения. Разбиение текстов входит в рецепт. `smoke` проверяет выравнивание, сбор реальных признаков, два коротких этапа обучения и оценку в `run-smoke`. Это проверка механики, не качества. Экспорт из неё невозможен.

```bash
just prepare
just train
just evaluate
just listen
```

`prepare` сохраняет состояния Silero и ответы учителей порциями, готовые порции используются повторно. `train` сначала учит на 9 216 примерах, затем смешивает оставшиеся с повтором старых и сравнивает обычные и экспоненциально усреднённые веса на проверочной выборке. Всего 22 016 обучающих текстов. Рабочий каталог — `$DATA_ROOT/research/ttslab/silero-rvc-training/run`. `evaluate` упаковывает `final/bridge.pt` в `review/bridge`, пишет косинусное сходство признаков, долю ошибок озвончения и среднюю абсолютную ошибку частоты на звонких кадрах в `review/scores.json`. Для слепого сравнения шум генератора одинаковый, громкость выровнена. Сравниваются целые фразы, не поток и не задержка.

Открой <http://127.0.0.1:18774/> (сменить порт — `just listen 18775`). Попроси оценить дикцию, окончания и тембр. Только после ответов смотри ключ `review/key.json`: 0 — учитель A, 1 — учитель B. Ответы — `review/answers.json`. Остановка — Ctrl+C. Не меняй пары во время оценки. Перед оценкой других весов перенеси каталог `review` в архив. До установки получи одобрение на слух: одних метрик недостаточно.

```bash
just export
just clean
```

`export` устанавливает проверенные `model.safetensors` и `model.sha256` в `$DATA_ROOT/model/rvc/bridge/`. Другие установленные веса не перезаписывает. Если решил заменить их, сначала перенеси весь прежний каталог `bridge` в резервную копию вне дерева обучения. Храни оба файла вместе. Рабочие веса Silero и голоса поставь отдельно из доверенного источника и проверь синтез русской фразы. Хеш проверяет целостность, не происхождение. `clean` удаляет рабочее дерево обучения вместе с голосами для сравнения, ответами, чекпойнтами, учителями и окружением рецепта. Установленный адаптер, общие модели и глобальный кеш uv остаются. Заранее сохрани нужные результаты.
