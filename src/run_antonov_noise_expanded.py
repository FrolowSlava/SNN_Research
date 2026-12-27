"""Расширенная серия MNIST. По умолчанию только проверка, без пула и записи."""
import argparse
import json
from multiprocessing import freeze_support
from pathlib import Path

from snn_parallel.coordinator import WORKERS, dry_run, execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="проверить план и файлы (по умолчанию)")
    modes.add_argument("--execute", metavar="SERIES_ID",
                       help="запуск или продолжение только после отдельного разрешения")
    parser.add_argument("--workers", choices=WORKERS, type=int, default=1)
    parser.add_argument("--json", action="store_true", help="сводка dry-run в JSON")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.execute is not None and args.json:
        parser.error("--json доступен для dry-run")
    try:
        if args.execute is not None:
            result = execute(root, args.execute, args.workers)
            return 0 if result["phase"] == "complete" else 130
        result = dry_run(root)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"Остановка. {exc}\n")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("Dry-run. Проверены манифест, исходные файлы и сохранённые результаты.")
        print("Завершено опытов", result["completed_runs"])
        print("Предстоит обучений", result["pending_trainings"], result["pending_training_ids"])
        print("Сохранено тестовых проходов", result["completed_passes"])
        print("Предстоит тестовых проходов", result["pending_passes"])
        print("Предстоит тестовых предъявлений", result["pending_presentations"])
    return 0


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
