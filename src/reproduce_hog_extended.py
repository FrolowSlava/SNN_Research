"""Воспроизведение архивного кода из корня проекта в отдельный новый файл."""
import argparse
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    archive = root / "results/svhn-hog-plasticity-v1/historical_analysis.py.txt"
    source = archive.read_text(encoding="utf8")
    if hashlib.sha256(source.encode()).hexdigest() != "ad4f1891adc287d911d53934fcedbf2814501314614268eedb0169f32dc15e8b":
        parser.error("Нарушена контрольная сумма архива")
    if Path.cwd() != root or args.out.exists():
        parser.error("Требуются корень проекта и новый путь")
    destination = "out=a.RESULTS/'analysis.json'"
    if source.count(destination) != 1:
        parser.error("Неизвестный формат")
    redirected = source.replace(destination, "out=destination_path")
    exec(compile(redirected, str(archive), "exec"), {"destination_path":args.out.resolve()})


if __name__ == "__main__":
    main()
