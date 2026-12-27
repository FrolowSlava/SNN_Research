"""Пассивная сводка по манифесту и сохранённым JSON расширенной серии MNIST."""

import argparse
import json
import sys
from pathlib import Path

from snn_parallel.analysis import plot, render_text, summarize
from snn_parallel.contracts import inspect_series, load_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true",
                        help="показать проходы, матрицы, данные по цифрам и недостающие ключи")
    parser.add_argument("--plot", action="store_true",
                        help="показать графики на экране, без сохранения")
    parser.add_argument("--json", action="store_true",
                        help="вывести полный отчёт в stdout в формате JSON")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        manifest = load_manifest(root)
        rows, states, _ = inspect_series(root, manifest, passive=True)
        report = summarize(manifest, rows, states=states)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        parser.exit(2, f"Невозможно проверить результаты. {exc}\n")

    if args.json:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    else:
        print(render_text(report, details=args.details))
    if args.plot:
        if not report["completed_passes"]:
            print("Нет данных для графиков.", file=sys.stderr)
        else:
            plot(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
