"""Официальный SVHN, воспроизводимый вход модели Антонова и описательная статистика.

Импорт не загружает файлы и не запускает симуляции. Только train и test.
"""

import hashlib
import json
import struct
import urllib.request
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BASE = "https://ufldl.stanford.edu/housenumbers/"
TFDS = ("https://raw.githubusercontent.com/tensorflow/datasets/master/"
        "tensorflow_datasets/datasets/svhn_cropped/checksums.tsv")
# N из описания Stanford, размер и SHA-256 из TFDS, MD5 из torchvision.datasets.SVHN.
REFERENCE = {
    "train": (73257, 182040794, "e26dedcc434d2e4c54c9b2d4a06d8373",
              "435e94d69a87fde4fd4d7f3dd208dfc32cb6ae8af2240d066de1df7508d083b8"),
    "test": (26032, 64275384, "eb5a983be6a315427106f1b164d9cef3",
             "cdce80dfb2a2c4c6160906d0bd7c68ec5a99d7ca4831afa54f09182025b6a75b"),
}


def _path(split):
    if split not in REFERENCE:
        raise ValueError("Разрешены только train и test")
    return DATA / f"{split}_32x32.mat"


def _verify(split, data):
    actual = (len(data), hashlib.md5(data).hexdigest(), hashlib.sha256(data).hexdigest())
    if actual != REFERENCE[split][1:]:
        raise ValueError(f"{split}: неверная длина или контрольная сумма MAT")
    return dict(zip(("size_bytes", "md5", "sha256"), actual))


def download_split(split):
    """Проверить существующий файл либо получить с сайта Stanford без перезаписи."""
    path = _path(split)
    if path.exists():
        _verify(split, path.read_bytes())
        return path
    with urllib.request.urlopen(BASE + path.name, timeout=120) as response:
        data = response.read(REFERENCE[split][1] + 1)
    _verify(split, data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(data)
    _verify(split, path.read_bytes())
    return path


def _read_split(split):
    path = _path(split)
    n = REFERENCE[split][0]
    with path.open("rb") as source:
        info = _verify(split, source.read())
        source.seek(0)
        mat = loadmat(source, variable_names=["X", "y"], mat_dtype=False)
    x, y = mat["X"], mat["y"]
    if x.shape != (32, 32, 3, n) or y.shape != (n, 1):
        raise ValueError(f"{split}: размеры X, y не соответствуют SVHN")
    if x.dtype != np.uint8 or y.dtype != np.uint8 or not np.array_equal(
            np.unique(y), np.arange(1, 11)):
        raise ValueError(f"{split}: проверьте тип данных и исходные метки")
    rgb = np.ascontiguousarray(x.transpose(3, 0, 1, 2))
    original = y[:, 0]
    labels = original.copy()
    labels[labels == 10] = 0
    if not np.array_equal(np.where(labels == 0, 10, labels), original):
        raise ValueError(f"{split}: ошибка при преобразовании меток")
    info.update(file=path.relative_to(ROOT).as_posix(), url=BASE + path.name,
                X_shape=list(x.shape), y_shape=list(y.shape),
                X_dtype=str(x.dtype), y_dtype=str(y.dtype),
                rgb_range=[int(rgb.min()), int(rgb.max())],
                original_counts_1_to_10=np.bincount(original)[1:].tolist())
    return rgb, labels, info


def load_split(split):
    """Вернуть исходные RGB в порядке NHWC и метки 0–9 без сетевого доступа."""
    rgb, labels, _ = _read_split(split)
    return rgb, labels


def preprocess(rgb):
    """Pillow L (0,299 R + 0,587 G + 0,114 B), затем билинейное уменьшение."""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[1:] != (32, 32, 3):
        raise ValueError("Ожидается uint8 [N, 32, 32, 3]")
    result = np.empty((len(rgb), 28, 28), dtype=np.uint8)
    for i, sample in enumerate(rgb):
        gray = Image.fromarray(sample).convert("L")
        result[i] = np.asarray(gray.resize((28, 28), Image.Resampling.BILINEAR))
    return result


def rates(gray):
    """Частоты для входов в построчном порядке, float32, в Гц."""
    gray = np.asarray(gray)
    if gray.dtype != np.uint8 or gray.ndim != 3 or gray.shape[1:] != (28, 28):
        raise ValueError("Ожидается uint8 [N, 28, 28]")
    return gray.reshape(-1, 784, order="C").astype(np.float32) / np.float32(4)


def _mnist(split):
    prefix, n = {"train": ("train", 60000), "test": ("t10k", 10000)}[split]
    raw = DATA / "MNIST/raw"
    x = (raw / f"{prefix}-images-idx3-ubyte").read_bytes()
    y = (raw / f"{prefix}-labels-idx1-ubyte").read_bytes()
    if (struct.unpack(">4I", x[:16]) != (2051, n, 28, 28)
            or struct.unpack(">2I", y[:8]) != (2049, n)):
        raise ValueError("Ошибка в заголовке IDX MNIST")
    return (np.frombuffer(x, np.uint8, offset=16).reshape(n, 28, 28),
            np.frombuffer(y, np.uint8, offset=8).reshape(n))


def _summary(values):
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "min": float(values.min()), "max": float(values.max())}


def _statistics(gray, labels):
    # Сначала сводка каждого изображения, затем разброс между изображениями.
    means = gray.mean(axis=(1, 2), dtype=np.float64)
    totals = np.concatenate([rates(gray[i:i + 1024]).sum(axis=1, dtype=np.float64)
                             for i in range(0, len(gray), 1024)])
    if not np.array_equal(totals, gray.sum(axis=(1, 2)) / 4):
        raise ValueError("Сумма частот изменилась при кодировании")
    return dict(count=len(gray), class_counts=np.bincount(labels).tolist(),
                pixel_range=[int(gray.min()), int(gray.max())],
                gray_sha256=hashlib.sha256(gray).hexdigest(),
                labels_sha256=hashlib.sha256(labels).hexdigest(),
                brightness=_summary(means), sum_hz=_summary(totals),
                expected_spikes=_summary(totals * 0.350))


def build_report():
    """Пассивная проверка всего набора, без синтеза спайков."""
    out = {"source": BASE, "sha256_reference": TFDS,
           "md5_reference": "torchvision/datasets/svhn.py",
           "versions": {p: version(p) for p in ("numpy", "scipy", "pillow", "torchvision")},
           "transform": "RGB uint8 -> Pillow L -> BILINEAR 28x28 uint8 -> C float32 / 4 Hz",
           "stimulus_seconds": 0.35, "sd_ddof": 1,
           "svhn": {}, "mnist": {}, "ratio": {}, "overlap": {}}
    hashes = {}
    for split in REFERENCE:
        rgb, labels, info = _read_split(split)
        gray = preprocess(rgb)
        hashes[split] = {key: {hashlib.sha256(a).digest() for a in images}
                         for key, images in (("rgb", rgb), ("gray", gray))}
        del rgb
        out["svhn"][split] = {**info, **_statistics(gray, labels)}
        del gray
        out["mnist"][split] = _statistics(*_mnist(split))
        out["ratio"][split] = (out["svhn"][split]["brightness"]["mean"]
                               / out["mnist"][split]["brightness"]["mean"])
    # Число различных изображений с побайтным совпадением между выборками.
    for key in ("rgb", "gray"):
        out["overlap"][key] = len(hashes["train"][key] & hashes["test"][key])
    return out


if __name__ == "__main__":
    for part in REFERENCE:
        download_split(part)
    report = build_report()
    target = ROOT / "technical/svhn/pilot01/data.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
               + "\n").encode("utf-8")
    if not target.exists():
        with target.open("xb") as stream:
            stream.write(encoded)
    if target.read_bytes() != encoded:
        raise ValueError("Существующий отчёт отличается, перезапись запрещена")
    print(target)
