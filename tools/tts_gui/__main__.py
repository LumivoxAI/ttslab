import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Локальное сравнение синтеза речи в браузере")
    parser.add_argument("--data", type=Path, help="Корень с model/ и reference/ (по умолчанию ../data от проекта)")
    parser.add_argument("--port", type=int, default=8080, help="Порт на 127.0.0.1 (8080)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Порт должен быть от 1 до 65535")
    from .app import run_app

    root = args.data or Path(__file__).resolve().parents[2].parent / "data"
    run_app(root.expanduser().resolve(), args.port)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # Ctrl+C during imports, before the server owns the signal.
        pass
