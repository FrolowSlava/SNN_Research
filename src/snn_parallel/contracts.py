"""Проверки общего протокола и файлов. Только стандартная библиотека, без pickle."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

MANIFEST = "results/mnist-antonov-noise-expanded-manifest.json"
MANIFEST_SHA = "494f422c1dd0b3e9340c1d5fe2d57090f1e61990ea21aae5c17b9692d4b35163"
STATE_HASHES = ("state_file_sha256", "full_state_sha256", "weights_sha256", "rng_state_sha256")
SCHEMA = "mnist-5net-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    # Ячейка 15 исходного блокнота, включая пробелы между элементами.
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def digest(obj):
    return sha(canonical(obj))


def _unique(items):
    result = {}
    for key, value in items:
        require(key not in result, f"Дублируется поле {key}")
        result[key] = value
    return result


def read_json(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        require(sha(raw) == expected, f"Не совпадает SHA-256 файла {path}")
    obj = json.loads(raw, object_pairs_hook=_unique)
    require(isinstance(obj, dict), f"Ожидался JSON-объект в {path}")
    return obj


def check_hash(value, name):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), f"Неверный {name}")


def signed(data):
    return {**data, "record_sha256": digest(data)}


def verify_signed(data):
    payload = {k: v for k, v in data.items() if k != "record_sha256"}
    require(data.get("record_sha256") == digest(payload), "Нарушена контрольная сумма записи")


def load_manifest(root):
    m = read_json(root / MANIFEST, MANIFEST_SHA)
    require(m["schema_version"] == 1 and m["reference_run_id"] == 1
            and m["new_run_ids"] == [2, 3, 4, 5], "Неверная версия серии")
    conditions = m["conditions_per_run"]
    expected = {("clean", 0.0, 0)} | {
        (kind, sigma, repeat) for kind in ("gaussian", "multiplicative")
        for sigma in (0.05, 0.1, 0.2, 0.3) for repeat in (1, 2, 3)
    }
    require(len(conditions) == 25 and expected == {
        (c["noise_type"], c["sigma"], c["noise_repeat"]) for c in conditions
    }, "Неполная сетка")
    keys = set()
    for i, run in enumerate(m["runs"], 1):
        require(run["run_id"] == i and run["run_key"] == f"{m['series_id']}/run-{i:02d}",
                "Неверный ID опыта")
        frozen = {k: run[k] for k in m["integrity"]["sampling_sha256_keys"]}
        require(digest(frozen) == run["sampling_sha256"], f"Изменён план опыта {i}")
        require(run["condition_keys"] == [condition_key(run, c) for c in conditions],
                "Неверный порядок условий")
        keys.update(run["condition_keys"])
    require(len(keys) == 125, "Ожидается 125 различных ключей")
    return m


def condition_key(run, condition):
    return run["run_key"] + "/" + condition["condition_id"]


def run_dir(root, run):
    require(run["run_id"] in (2, 3, 4, 5), "Для опыта № 1 запись запрещена")
    directory = root / run["planned_output_root"]
    require(directory.parent == root / "checkpoints" and directory.name == run["run_label"]
            and directory.resolve() == root.resolve() / "checkpoints" / directory.name,
            f"Недопустимый путь {directory}")
    return directory


def verify_sources(root, m):
    """Только координатор. Анализатору не нужны двоичные данные, код и окружение."""
    specs = [v for v in m["sources"].values() if isinstance(v, dict) and "path" in v]
    specs.append(m["runs"][0]["source"]["checkpoint_state"])
    for split in ("train_split", "test_split"):
        specs.extend(m["sampling"][split][k] for k in ("images", "labels"))
    for ref in specs:
        path = root / ref["path"]
        with path.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == ref["sha256"],
                    f"Изменён первичный файл {path}")


def immutable_settings(m, run):
    return dict(schema=SCHEMA, manifest_sha256=MANIFEST_SHA, series_id=m["series_id"],
                model=m["model"], testing=m["testing"], sampling=m["sampling"],
                epochs=m["epochs"], training_noise=m["training_noise"], run=run)


def check_time(x):
    require(type(x) in (float, int) and math.isfinite(x) and x >= 0, "Некорректное время")


def validate_metadata(m, run, metadata, runtime=None):
    verify_signed(metadata)
    require(metadata["configuration"] == immutable_settings(m, run), "Конфликт конфигураций")
    for k in STATE_HASHES:
        check_hash(metadata[k], k)
    check_time(metadata["train_seconds"])
    if runtime is not None:
        require(metadata["runtime"] == runtime, "Изменились версия среды или вычислительный код")
    check_hash(metadata["runtime"]["code_sha256"], "код модели")


def validate_metrics(metrics):
    cm = metrics["cm"]
    require(isinstance(cm, list) and len(cm) == 3 and all(
        isinstance(row, list) and len(row) == 3
        and all(type(v) is int and v >= 0 for v in row) and sum(row) == 100
        for row in cm), "Матрица ошибок несовместима с выборкой 3 × 100")
    diag = [cm[i][i] for i in range(3)]
    correct = sum(diag)
    require(metrics["correct_by_class"] == diag and metrics["correct"] == correct
            and metrics["incorrect"] == 300 - correct
            and metrics["accuracy"] == correct / 300, "Метрики не согласуются с диагональю")
    require(0 <= metrics["silence_pct"] <= metrics["ties_pct"] <= 100,
            "Неверные доли ничьих и молчания")
    check_time(metrics["test_seconds"])


def validate_images(run, rows, metrics, truth=None):
    """Независимо считаем матрицу и диагностические показатели из всех 300 строк."""
    require(isinstance(rows, list) and len(rows) == 300, "Ожидалось 300 индивидуальных записей")
    classes = run["classes"]
    cm = [[0] * 3 for _ in classes]
    ties = silences = 0
    for pos, (row, idx) in enumerate(zip(rows, run["test_indices"], strict=True)):
        counts = row["group_spike_counts"]
        require(isinstance(counts, list) and len(counts) == 3
                and all(type(v) is int and v >= 0 for v in counts), "Неверные счётчики спайков")
        winner = counts.index(max(counts))
        tie = counts.count(max(counts)) > 1
        silent = sum(counts) == 0
        actual = row["true_digit"]
        require(row["position"] == pos and row["test_index"] == idx
                and type(actual) is int and actual in classes
                and (truth is None or actual == truth[pos])
                and row["predicted_digit"] == classes[winner]
                and row["tie"] is tie and row["silence"] is silent,
                f"Расхождение на позиции {pos}, индекс MNIST {idx}")
        cm[classes.index(actual)][winner] += 1
        ties += tie
        silences += silent
    require(cm == metrics["cm"] and metrics["ties_pct"] == 100 * ties / 300
            and metrics["silence_pct"] == 100 * silences / 300,
            "Индивидуальные записи расходятся с агрегатами")


def result_context(run, condition, metadata, input_hash, field_hash):
    check_hash(input_hash, "input_sha256")
    repeat = condition["noise_repeat"]
    if repeat:
        check_hash(field_hash, "noise_field_sha256")
    else:
        require(field_hash is None, "Поле шума в чистом контроле")
    return dict(schema=SCHEMA, manifest_sha256=MANIFEST_SHA,
                key=condition_key(run, condition), condition=condition,
                sampling_sha256=run["sampling_sha256"],
                training_record_sha256=metadata["record_sha256"],
                state_file_sha256=metadata["state_file_sha256"],
                code_sha256=metadata["runtime"]["code_sha256"],
                test_seed=run["seeds"]["test_seed"],
                noise_seed_uint64=run["noise_realization_seeds_uint64_decimal"].get(str(repeat)),
                input_sha256=input_hash, noise_field_sha256=field_hash)


def validate_new_record(run, condition, metadata, record, images, truth=None):
    verify_signed(record)
    ctx = record["context"]
    expected = result_context(run, condition, metadata, ctx["input_sha256"], ctx["noise_field_sha256"])
    require(ctx == expected and record["context_sha256"] == digest(ctx),
            "Контекст результата не соответствует условию")
    require(images["key"] == ctx["key"] and images["context_sha256"] == digest(ctx),
            "Индивидуальные данные другого прохода")
    validate_metrics(record["metrics"])
    validate_images(run, images["per_image"], record["metrics"], truth)


def check_fields(fields, run, condition, field_hash):
    repeat = condition["noise_repeat"]
    if repeat:
        key = (run["run_id"], repeat)
        require(fields.setdefault(key, field_hash) == field_hash,
                f"Разные поля шума в одном повторе {key}")
        require(field_hash not in (v for k, v in fields.items() if k != key),
                "Поле шума повторяется для разных реализаций")


def _row(run, condition, metrics, train_seconds):
    return dict(run_id=run["run_id"], classes=run["classes"], **condition,
                metrics=metrics, train_seconds=train_seconds)


def _reference(root, m, passive, fields):
    run = m["runs"][0]
    src = run["source"]
    def pinned(ref):
        return read_json(root / ref["path"], ref["sha256"])
    metadata = pinned(src["metadata"])
    config = pinned(src["configuration"])
    plan = pinned(src["plan"])
    status = pinned(src["run_status"])
    require(config["seeds"] == run["seeds"] and config["test_indices"] == run["test_indices"]
            and metadata["signature"] == config["training_signature"]
            and metadata["signature"]["train_indices"] == run["train_indices"]
            and metadata["signature"]["classes"] == run["classes"]
            and digest(plan) == src["plan_sha256"]
            and digest(config) == src["evaluation_config_sha256"]
            and metadata["state_file_sha256"] == src["checkpoint_state"]["sha256"]
            and status["completed_passes"] == 25, "Конфликт с исходным опытом № 1")
    rows = {}
    for c in m["conditions_per_run"]:
        ref = src["results_by_condition"][c["condition_id"]]
        try:
            rec = pinned(ref)
        except FileNotFoundError:
            if passive:
                continue
            raise
        verify_signed(rec)
        context = rec["context"]
        require(rec["record_sha256"] == ref["record_sha256"]
                and digest(context) == ref["context_sha256"]
                and all(context[k] == metadata[k] for k in STATE_HASHES)
                and all(context["condition"][k] == c[k]
                        for k in ("noise_type", "sigma", "noise_repeat")),
                "Конфликт ссылок на опыт № 1")
        check_fields(fields, run, c, context["condition"]["noise_field_sha256"])
        validate_metrics(rec["metrics"])
        rows[condition_key(run, c)] = _row(run, c, rec["metrics"], metadata["train_seconds"])
    return rows

def test_labels(root, m, run):
    raw = (root / m["sampling"]["test_split"]["labels"]["path"]).read_bytes()
    require(sha(raw) == m["sampling"]["test_split"]["labels"]["sha256"], "Изменены метки MNIST")
    return [raw[8 + i] for i in run["test_indices"]]


def bundle_paths(root, run, condition=None):
    home = run_dir(root, run)
    name = "checkpoint" if condition is None else condition["condition_id"]
    target = home / name
    receipt = home / "receipts" / (name + ".json")
    for p in (target, receipt, home / ("." + name + ".pending")):
        require(p.resolve() == home.resolve() / p.relative_to(home),
                f"Недопустимая ссылка в каталоге результатов {p}")
    return target, receipt


def verify_bundle(directory, m, run, condition=None, metadata=None, *, passive=False,
                  runtime=None, truth=None):
    if condition is None:
        data = read_json(directory / "metadata.json")
        validate_metadata(m, run, data, runtime)
        if not passive:
            state = directory / "state.brian2"
            require(state.resolve().parent == directory.resolve()
                    and sha(state.read_bytes()) == data["state_file_sha256"],
                    f"Повреждено сохранённое состояние {directory}")
        return data
    rec = read_json(directory / "result.json")
    images = read_json(directory / "images.json", rec["images_file_sha256"])
    validate_new_record(run, condition, metadata, rec, images, truth)
    return rec


def _read_published(root, m, run, condition=None, metadata=None, **options):
    target, receipt = bundle_paths(root, run, condition)
    if not target.is_dir():
        require(not target.exists(), f"Занят путь {target}")
        if options["passive"]:
            return None
        require(not receipt.exists(), f"Отсутствует зарегистрированный результат {target}")
        return None
    try:
        record = verify_bundle(target, m, run, condition, metadata, **options)
    except FileNotFoundError:
        if options["passive"]:
            return None
        raise
    if receipt.exists():
        require(read_json(receipt) == {"record_sha256": record["record_sha256"]},
                f"Изменён опубликованный результат {target}")
    return record


def inspect_series(root, m, *, passive, runtime=None):
    """Отсутствие результата допустимо. Незавершённые служебные папки не читаются."""
    fields, states = {}, {}
    rows = _reference(root, m, passive, fields)
    for run in m["runs"][1:]:
        home = run_dir(root, run)
        if not passive and home.exists():
            names = {"checkpoint", "receipts", *(c["condition_id"] for c in m["conditions_per_run"])}
            unexpected = [p.name for p in home.iterdir()
                          if p.name not in names and not p.name.startswith(".")]
            require(not unexpected, f"Посторонние результаты в {home}: {unexpected}")
        meta = _read_published(root, m, run, passive=passive, runtime=runtime)
        if meta is not None:
            states[run["run_id"]] = meta
        truth = None if passive else test_labels(root, m, run)
        for c in m["conditions_per_run"]:
            target, receipt = bundle_paths(root, run, c)
            if meta is None:
                if not passive:
                    require(not target.exists() and not receipt.exists(),
                            f"Обнаружен тест без обученного состояния {target}")
                continue
            rec = _read_published(root, m, run, c, meta, passive=passive, truth=truth)
            if rec is None:
                continue
            check_fields(fields, run, c, rec["context"]["noise_field_sha256"])
            rows[condition_key(run, c)] = _row(run, c, rec["metrics"], meta["train_seconds"])
    return rows, states, fields


def scan_results(root, m, *, passive=True):
    try:
        return inspect_series(root, m, passive=passive)[0]
    except (KeyError, IndexError, TypeError, OverflowError) as error:
        raise ValueError(f"Ошибка структуры записи: {error}") from error
