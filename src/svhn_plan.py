"""Фиксация и пассивная проверка чистой серии SVHN и отдельного пилота.

Запуск без аргументов повторно формирует выборки в памяти и сверяет оба JSON.
Флаг --register создаёт только недостающие записи. Импорта Brian2 и запуска
модели здесь нет. Научная серия остаётся без разрешения на исполнение.
"""
import argparse
import hashlib
import json
import platform
import random
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np

from snn_parallel.contracts import read_json, require, sha, signed, verify_signed
from snn_parallel.storage import write_new
from svhn_data import load_split, preprocess, rates


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/svhn-antonov-clean-manifest.json"
PILOT = ROOT / "technical/svhn/pilot01/plan.json"
SIZES = (10, 20, 30, 40, 50)
SPLITS = ("train", "test")


def select_experiment(series, n, train_labels, test_labels, *, pilot=False):
    """Повтор алгоритма select_experiment основного протокола MNIST."""
    valid = (series, n) == (1, 3) if pilot else series in range(1, 6) and n in SIZES
    require(valid, "Недопустимая пара серии и объёма обучения")
    seed = 2026 + 10000 * series + 13 * n
    classes = random.Random(seed).sample(range(10), 3)
    rng = np.random.default_rng(seed + 1)
    k = 3 if pilot else 100
    train, test = [], []
    # Один генератор на опыт. Чередование train и test влияет на отбор.
    for digit in classes:
        train.extend(rng.choice(np.flatnonzero(train_labels == digit), n, replace=False).tolist())
        test.extend(rng.choice(np.flatnonzero(test_labels == digit), k, replace=False).tolist())
    return {
        "run_id": "svhn-pilot01" if pilot else f"svhn-clean-s{series}-n{n}",
        "series": series, "train_per_class": n, "test_per_class": k,
        "seed": seed, "sample_seed": seed + 1, "classes": classes,
        "train_indices": sorted(train), "test_indices": sorted(test),
    }


def _file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _record(run, data):
    """Проверить баланс и закрепить именно те байты, которые получит модель."""
    for split in SPLITS:
        images, labels = data[split]
        indices = run[f"{split}_indices"]
        count = run[f"{split}_per_class"]
        size = count * 3
        require(indices == sorted(set(indices)) and len(indices) == size
                and 0 <= indices[0] <= indices[-1] < len(labels), f"Индексы {split}")
        y = labels[indices]
        require(all(np.count_nonzero(y == d) == count for d in run["classes"]),
                f"Баланс классов {split}")
        rgb = images[indices]
        gray = preprocess(rgb)
        hz = rates(gray)
        require(gray.shape == (size, 28, 28) and gray.dtype == np.uint8, "Форма или тип серого входа")
        require(hz.shape == (size, 784) and hz.dtype == np.float32
                and np.array_equal(hz, gray.reshape(size, 784).astype(np.float32) / 4.0),
                "Неверные частоты Пуассона")
        run[f"{split}_labels"] = y.tolist()
        run[f"{split}_sha256"] = {
            "indices": sha(np.asarray(indices, dtype="<i8").tobytes()),
            "labels": sha(y.tobytes()), "rgb": sha(rgb.tobytes()),
            "gray": sha(gray.tobytes()), "rates": sha(hz.astype("<f4", copy=False).tobytes()),
        }
    return signed(run)


def _overlap(runs, data):
    """Совпадения не служат поводом повторно выбирать примеры или классы."""
    summary, hashes = {}, {}
    for split in SPLITS:
        groups = [set(run[f"{split}_indices"]) for run in runs]
        unique = sorted(set.union(*groups))
        shared = [len(a & b) for a, b in combinations(groups, 2)]
        summary[split] = {
            "unique_indices": len(unique),
            "pairs_with_common_indices": sum(x > 0 for x in shared),
            "max_pairwise_common_indices": max(shared, default=0),
        }
        rgb = data[split][0][unique]
        hashes[split] = {
            "rgb": {sha(image.tobytes()) for image in rgb},
            "gray": {sha(image.tobytes()) for image in preprocess(rgb)},
        }
    summary["identical_train_test_contents"] = {
        kind: len(hashes["train"][kind] & hashes["test"][kind]) for kind in ("rgb", "gray")
    }
    return summary


def build_plan(data, sources, *, pilot):
    pairs = [(1, 3)] if pilot else [(s, n) for s in range(1, 6) for n in SIZES]
    runs = [_record(select_experiment(s, n, data["train"][1], data["test"][1],
                                      pilot=pilot), data) for s, n in pairs]
    totals = {split: sum(len(r[f"{split}_indices"]) for r in runs) for split in SPLITS}
    expected = (1, 9, 9) if pilot else (25, 2250, 7500)
    require((len(runs), totals["train"], totals["test"]) == expected, "Объём серии")
    require(len({r["seed"] for r in runs}) == len(runs), "Повтор seed")
    return signed({
        "schema_version": 1,
        "series_id": "svhn-pilot01" if pilot else "svhn-antonov-clean-5x5-v1",
        "protocol": "technical_pilot" if pilot else "paper",
        "execution_authorized": pilot,
        "include_in_scientific_analysis": not pilot,
        "dataset": "SVHN Cropped Digits",
        "splits": list(SPLITS),
        "noise": None,
        "preprocessing": {
            "labels": "10 -> 0", "rgb": "uint8 NHWC 32x32x3",
            "gray": "Pillow convert('L'), resize((28,28), Image.Resampling.BILINEAR), uint8",
            "rates": "C order, 784, float32, p/4 Hz",
        },
        "sampling": {
            "seed": "2026 + 10000*series + 13*train_per_class",
            "classes": "random.Random(seed).sample(range(10), 3)",
            "indices": "default_rng(seed+1), train then test per digit, replace=False, sorted by split",
            "index_base": 0,
        },
        "model": {
            "class": "OriginalAntonovModel", "learning": "STDP+All-LTD",
            "backend": "numpy", "input": 784, "excitatory": 30, "inhibitory": 30,
            "plastic_synapses": 23520, "dt_ms": 0.1, "stimulus_ms": 350, "rest_ms": 150,
            "rng": "one Brian2 seed at initialization, continuous train and test",
            "decision": "first argmax over ordered groups of 10, stimulus only",
        },
        "versions": {"python": platform.python_version(),
                     **{pkg: version(pkg) for pkg in ("numpy", "scipy", "Pillow", "brian2")}},
        "files_sha256": sources,
        "array_sha256_format": "C order bytes, indices <i8, labels/rgb/gray u1, rates <f4",
        "trainings": len(runs), "test_passes": len(runs), "presentations": totals,
        "overlap": _overlap(runs, data),
        "runs": runs,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true", help="создать отсутствующие планы")
    args = parser.parse_args()
    files = ("src/svhn_plan.py", "src/svhn_data.py", "src/snn_parallel/antonov.py",
             "data/train_32x32.mat", "data/test_32x32.mat")
    sources = {f: _file_sha256(ROOT / f) for f in files}
    data = {split: load_split(split) for split in SPLITS}
    for split, expected in zip(SPLITS, (73257, 26032)):
        rgb, labels = data[split]
        require(rgb.shape == (expected, 32, 32, 3) and rgb.dtype == np.uint8, f"RGB {split}")
        require(labels.shape == (expected,) and labels.dtype == np.uint8
                and np.unique(labels).tolist() == list(range(10)), f"Метки {split}")
    plans = [(path, build_plan(data, sources, pilot=pilot))
             for path, pilot in ((MANIFEST, False), (PILOT, True))]
    for path, plan in plans:
        raw = (json.dumps(plan, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
        if args.register and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            write_new(path, raw)
        saved = read_json(path, expected=sha(raw))
        verify_signed(saved)
        for run in saved["runs"]:
            verify_signed(run)
        print(path.relative_to(ROOT), saved["presentations"], "SHA-256", sha(raw))


if __name__ == "__main__":
    main()
