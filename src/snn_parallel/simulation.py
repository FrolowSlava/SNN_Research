"""Одна задача рабочего процесса, без публикации результатов.

Данные, seed и порядок поступают из проверенного манифеста. Обучение и
тестирование повторяют порядок операций ячеек 15–16 основного блокнота.
Каждый проход получает новую сеть и восстанавливает состояние с диска.
Даже при повторном использовании процесса сеть между задачами не передаётся.
"""

import gc
import hashlib
import math
import platform
import struct
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def _check_run(manifest, run):
    number = run["run_id"]
    if type(number) is not int or number not in (2, 3, 4, 5):
        raise ValueError("Разрешены только новые опыты № 2–5.")
    if number not in manifest["new_run_ids"] or run != manifest["runs"][number - 1]:
        raise ValueError("Задача не соответствует манифесту.")


def _runtime(manifest):
    # Численные библиотеки загружаются в worker после настройки числа потоков.
    from . import antonov as core

    reference = manifest["sources"]["reference_runtime"]
    actual = {
        "python": platform.python_version(),
        "brian2": core.b2.__version__,
        "numpy": core.np.__version__,
        "codegen": str(core.b2.prefs.codegen.target),
        "dt_ms": core.DT_MS,
        "present_ms": core.PRESENT_MS,
        "rest_ms": core.REST_MS,
        "neurons_per_class": core.NEURONS_PER_CLASS,
    }
    for key, value in actual.items():
        if value != reference[key]:
            raise RuntimeError(f"Несовместимый параметр {key} = {value!r}.")
    if version("scikit-learn") != manifest["sources"]["reference_scikit_learn"]:
        raise RuntimeError("Версия scikit-learn отличается от версии опыта № 1.")
    # Освобождаем циклические ссылки предыдущей задачи до создания объектов Brian2.
    gc.collect()
    return core


def _verified_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Несовпадение SHA-256 файла {path}.")
    return data


def _sample(root, manifest, run, split):
    """Эквивалент выхода ячейки 8 из локальных IDX по готовым индексам."""
    import numpy as np

    from .antonov import _array_digest

    spec = manifest["sampling"][f"{split}_split"]
    indices = run[f"{split}_indices"]
    count = spec["count"]
    per_class = run[f"{split}_per_class"]
    if (
        len(indices) != (120 if split == "train" else 300)
        or indices != sorted(set(indices))
        or any(type(i) is not int or not 0 <= i < count for i in indices)
    ):
        raise ValueError(f"Недопустимые индексы MNIST {split}.")

    def select(key, magic, shape):
        source = spec[key]
        data = _verified_bytes(root / source["path"], source["sha256"])
        header = struct.pack(f">{len(shape) + 1}I", magic, *shape)
        if not data.startswith(header) or len(data) != len(header) + math.prod(shape):
            raise ValueError(f"Неверный формат IDX {split}/{key}.")
        array = np.frombuffer(data, dtype=np.uint8, offset=len(header)).reshape(shape)
        return array[indices]

    pixels = select("images", 2051, (count, 28, 28))
    labels = select("labels", 2049, (count,)).astype(np.int64)
    if _array_digest(pixels, labels) != run[f"{split}_data_sha256"]:
        raise ValueError(f"Не совпадают данные или порядок предъявлений {split}.")
    if any(np.count_nonzero(labels == c) != per_class for c in run["classes"]):
        raise ValueError(f"Нарушена балансировка классов {split}.")
    return pixels, labels


def _check_time(model, presentations):
    from .antonov import DT_MS, PRESENT_MS, REST_MS, b2

    expected_ms = presentations * (PRESENT_MS + REST_MS)
    steps = model.poisson.clock.variables["timestep"].get_value().item()
    if steps != round(expected_ms / DT_MS) or not math.isclose(
        float(model.network.t / b2.ms), expected_ms, rel_tol=0, abs_tol=1e-6
    ):
        raise RuntimeError("Часы Brian2 не соответствуют числу предъявлений.")


def _state_digests(model):
    from . import antonov as core

    return {
        "full_state_sha256": core._full_state_digest(model),
        "weights_sha256": core._synaptic_weights_digest(model),
        "rng_state_sha256": core._state_value_digest(core.b2.get_device().get_random_state()),
    }


def train(root: Path, manifest: dict, run: dict) -> dict:
    """Однократное чистое обучение и возврат полного снимка координатору."""
    _check_run(manifest, run)
    core = _runtime(manifest)
    pixels, labels = _sample(root, manifest, run, "train")
    test_pixels, _ = _sample(root, manifest, run, "test")
    train_images = {image.tobytes() for image in pixels}
    if any(image.tobytes() in train_images for image in test_pixels):
        raise ValueError("Выборки train и test содержат совпадающие изображения.")

    seeds = run["seeds"]
    model = core.OriginalAntonovModel(run["classes"], seeds["init_seed"])
    started = perf_counter()
    core._train_clean(model, {
        "train_seed": seeds["train_seed"], "train_pixels": pixels, "train_labels": labels,
    })
    elapsed = perf_counter() - started
    _check_time(model, len(labels))
    with TemporaryDirectory(prefix="snn-train-") as directory:
        path = Path(directory) / "state.brian2"
        model.network.store(core.CHECKPOINT_PHASE, filename=str(path))
        state = path.read_bytes()
    return {"state_bytes": state, "train_seconds": elapsed, **_state_digests(model)}


def _rates(manifest, run, condition, pixels):
    from . import antonov as core

    space = manifest["testing"]["noise_space"]
    if condition["noise_type"] == "clean":
        rates = core.clean_rates(pixels)
        core._verify_zero_noise(pixels, rates, ("gaussian", "multiplicative"), space)
        return rates, None

    # Одно и то же поле для всех восьми ненулевых условий данного повтора.
    repeat = condition["noise_repeat"]
    seed, field = core._noise_realization(run["seeds"]["noise_seed"], repeat, pixels.shape)
    if str(seed) != run["noise_realization_seeds_uint64_decimal"][str(repeat)]:
        raise ValueError("Seed поля шума не соответствует манифесту.")
    noisy = core.noisy_pixels(
        pixels, condition["noise_type"], condition["sigma"], field, noise_space=space
    )
    return core.clean_rates(noisy), core._array_digest(field)


def _per_image(indices, responses):
    for position, (index, response) in enumerate(zip(indices, responses, strict=True)):
        truth, prediction, counts = response
        yield {
            "test_index": index,
            "position": position,
            "true_digit": truth,
            "predicted_digit": prediction,
            "tie": counts.count(max(counts)) > 1,
            "silence": sum(counts) == 0,
            "group_spike_counts": counts,
        }


def evaluate(
    root: Path, manifest: dict, run: dict, condition: dict, state_path: Path, metadata: dict
) -> dict:
    """Один полный проход в порядке test_indices с неизменяемыми весами."""
    _check_run(manifest, run)
    if condition not in manifest["conditions_per_run"]:
        raise ValueError("Условие отсутствует в манифесте.")
    state = _verified_bytes(state_path, metadata["state_file_sha256"])
    core = _runtime(manifest)
    pixels, labels = _sample(root, manifest, run, "test")
    rates, field_hash = _rates(manifest, run, condition, pixels)
    np = core.np
    if rates.shape != (300, 784) or not np.isfinite(rates).all() or np.any(
        (rates < 0) | (rates > 63.75)
    ):
        raise ValueError("Неверная форма или диапазон частот Пуассона.")
    input_hash = core._array_digest(rates, labels)

    seeds = run["seeds"]
    model = core.OriginalAntonovModel(run["classes"], seeds["init_seed"])
    # Brian2 использует pickle. Восстанавливаем только собственный доверенный
    # checkpoint, передавая именно те байты, для которых проверен SHA-256.
    with TemporaryDirectory(prefix="snn-test-") as directory:
        path = Path(directory) / "state.brian2"
        path.write_bytes(state)
        model.network.restore(core.CHECKPOINT_PHASE, filename=str(path), restore_random_state=True)
    for key, digest in _state_digests(model).items():
        if digest != metadata[key]:
            raise RuntimeError(f"Состояние после восстановления отличается по {key}.")
    _check_time(model, len(run["train_indices"]))
    core.b2.seed(int(seeds["test_seed"]))
    started = perf_counter()
    metrics = model.evaluate(rates, labels)
    metrics["test_seconds"] = perf_counter() - started

    _check_time(model, len(run["train_indices"]) + len(labels))
    for syn in model.s1:
        if np.any(syn.lr1[:] != 0) or np.any(syn.lr2[:] != 0):
            raise RuntimeError("Синаптическое обучение было активно при тестировании.")
    if core._synaptic_weights_digest(model) != metadata["weights_sha256"]:
        raise RuntimeError("Синаптические веса изменились во время теста.")
    metrics = core._validated_evaluation_metrics(metrics, labels, model.classes)
    metrics["cm"] = metrics["cm"].tolist()
    return {
        "metrics": metrics,
        "per_image": list(_per_image(run["test_indices"], model.responses)),
        "input_sha256": input_hash,
        "noise_field_sha256": field_hash,
    }
