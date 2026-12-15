# Разработка

[TTSlab](index.md) · [English](../en/development.md)

Нужны Linux, Python 3.13–3.14, uv и just. В клоне выполните `just sync`.
Для нового общего окружения `just postclone` использует `/usr/bin/python3`,
системные пакеты Python и все пакеты и группы workspace без дополнений для моделей.

В workspace Lumivox вместо Git-зависимости Core используется локальный `core/`
в режиме editable. В отдельном клоне uv получает Core с GitHub и фиксирует
коммит master в `uv.lock`. Для явного обновления: `uv lock --upgrade-package lumivox-core`.
`just lock` и `just lock_check` работают с активным workspace. При изменении
зависимостей обновите также `uv.lock` в отдельном клоне вне workspace.

В группу dev входят зависимости для автономных тестов громкости.
Запуск без весов моделей: `uv run pytest tests/test_loudness.py`.

Команды: `just --list`, `just fmt`, `just lint_fix`, затем `just precommit`
(проверка lock-файла, формата, линтер, строгий mypy и pytest). Обычная
конфигурация pytest пропускает тесты с локальными моделями. Запустить тест
Silero с закреплёнными файлами моделей можно так:

```sh
uv run --extra silero pytest -m model tests/test_silero_model.py
```

Перед запуском положите закреплённые файлы в
`../data/model/silero/v5_6_ru.pt` и `../data/model/silero/v3_en.pt` (набор тестов не
скачивает веса). URL, хеши и лицензию см. в
[руководстве пользователя](index.md). `just build` собирает wheel и архив
исходников без локальных подмен. См. [БЗ](../../AGENTS.md).

`just benchmark` измеряет задержки, скорость и память на прогретой CUDA-модели
и выдаёт JSON. Короткий контроль на CPU: `just benchmark --device cpu --repeats 3`.
Корень данных задаётся через `--data`. [Методика и результаты](../../.agent/research/assistant.md).
