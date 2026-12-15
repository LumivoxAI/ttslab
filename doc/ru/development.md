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

Команды: `just --list`, `just fmt`, `just lint_fix`, затем `just precommit`
(проверка lock-файла, формата, линтер, строгий mypy и pytest). `just build`
собирает wheel и архив исходников без локальных подмен. См. [БЗ](../../AGENTS.md).
