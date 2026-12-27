"""План, проверка и атомарное хранение чистых опытов SVHN. Без импорта Brian2."""
import io
import math
import platform
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np

from snn_parallel.contracts import (
    check_hash, digest, read_json, require, sha, signed, verify_signed,
)
from snn_parallel.storage import atomic_json, write_new

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/svhn-antonov-clean-manifest.json"
MANIFEST_SHA = "8a4558bb77fea727be7b753bd0465a75db1cd887ef5ecf59b417293ccefdc54c"
SCIENCE = ROOT / "checkpoints/svhn-antonov-clean-5x5-v1"
TECH = ROOT / "technical/svhn/benchmark01"
STATE = "post_training.brian2"


def load_science():
    plan = read_json(MANIFEST, expected=MANIFEST_SHA)
    verify_signed(plan)
    require(plan["protocol"] == "paper" and plan["execution_authorized"] is False
            and plan["noise"] is None and plan["series_id"] == SCIENCE.name, "Регистрация SVHN")
    validate_runs(plan["runs"])
    keys = [(r["series"], r["train_per_class"]) for r in plan["runs"]]
    require(keys == [(s, n) for s in range(1, 6) for n in range(10, 51, 10)]
            and all(r["test_per_class"] == 100 for r in plan["runs"]), "Сетка опытов")
    return plan


def validate_runs(runs):
    for key in ("run_id", "seed"):
        require(len(set(r[key] for r in runs)) == len(runs), f"Повтор {key}")
    for r in runs:
        verify_signed(r)
        require(len(set(r["classes"])) == len(r["classes"]) == 3, "Классы")
        for part in ("train", "test"):
            idx = r[part+"_indices"]
            y = r[part+"_labels"]
            n = r[part+"_per_class"]
            require(len(idx) == len(y) == n*3 and idx == sorted(set(idx))
                    and all(y.count(c) == n for c in r["classes"]), "Индексы и баланс")


def prepare(plan, data=None):
    """Проверить источники и пересобрать выборки до выдачи первой задачи."""
    from svhn_data import load_split, preprocess, rates
    from svhn_plan import _file_sha256, build_plan
    verify_signed(plan)
    validate_runs(plan["runs"])
    if plan["protocol"] == "paper":
        require(plan == load_science(), "Подмена научного плана")
        for key, v in plan["versions"].items():
            require(v == (platform.python_version() if key == "python" else version(key)), key)
        for name, h in plan["files_sha256"].items():
            require(_file_sha256(ROOT / name) == h, f"Изменён {name}")
    else:
        require(plan["protocol"] == "benchmark" and not plan["include_in_scientific_analysis"],
                "Неизвестный протокол")
    if data is None:
        data = {part: load_split(part) for part in ("train", "test")}
    if plan["protocol"] == "paper":
        require(build_plan(data, plan["files_sha256"], pilot=False) == plan,
                "Повторная выборка не совпала с регистрацией")
    inputs = {}
    for run in plan["runs"]:
        task = {}
        for part, (rgb, labels) in data.items():
            idx = np.array(run[part+"_indices"], dtype="<i8")
            x, y = rgb[idx], labels[idx]
            g = preprocess(x)
            arrays = dict(indices=idx, labels=y, rgb=x, gray=g, rates=rates(g))
            require({k: sha(a.tobytes()) for k, a in arrays.items()} == run[part+"_sha256"]
                    and y.tolist() == run[part+"_labels"], "Расхождение байтов входа")
            task[part] = (g, y)
        inputs[run["run_id"]] = task
    return inputs


def context(plan):
    paths = ["svhn_data", "svhn_engine", "svhn_plan", "svhn_series", "run_svhn_clean",
             "svhn_telemetry", *("snn_parallel/"+name for name in
             ("antonov", "simulation", "storage", "contracts", "resources", "local_monitor"))]
    return signed(dict(plan_sha256=plan["record_sha256"], protocol=plan["protocol"],
                       python=platform.python_version(),
                       packages={p:version(p) for p in ("brian2","numpy","scipy","Pillow","scikit-learn")},
                       code={p:sha((ROOT/"src"/(p+".py")).read_bytes()) for p in paths}))


def validate_phase(run, record, part):
    """Повторный подсчёт из индивидуальных записей в порядке манифеста."""
    classes = run["classes"]
    rows = record[part]
    require([r["index"] for r in rows] == run[part+"_indices"] and
            [r["truth"] for r in rows] == run[part+"_labels"], "Состав предъявлений")
    times = record[part+"_seconds"]
    require(math.isfinite(times) and times > 0, "Длительность")
    cm = [[0]*3 for _ in classes]
    ties = silent = 0
    for row in rows:
        require(math.isfinite(row["seconds"]) and row["seconds"] > 0 and
                0 <= row["expected_input"] <= .35*784*63.75, "Окно")
        for name, ms in (("stimulus",350), ("rest",150)):
            w = row[name]
            require(w["ms"] == ms and type(w["input"]) is int and
                    0 <= w["input"] <= (3500*784 if ms == 350 else 0), "Спайки на входе")
            for key, total in (("e_counts","excitatory"), ("i_counts","inhibitory")):
                counts = w[key]
                require(len(counts) == 30 and all(type(v) is int and v >= 0 for v in counts)
                        and sum(counts) == w[total], "Счётчики нейронов")
            require(w["groups"] == [sum(w["e_counts"][k:k+10]) for k in (0,10,20)], "Группы")
        if part == "test":
            g = row["stimulus"]["groups"]
            j = g.index(max(g))
            tie, quiet = g.count(max(g)) > 1, sum(g) == 0
            require(row["predicted"] == classes[j] and row["tie"] == tie
                    and row["silent"] == quiet, "Ответ по спайкам")
            cm[classes.index(row["truth"])][j] += 1
            ties += tie
            silent += quiet
    if part == "test":
        diag = [cm[i][i] for i in range(3)]
        require(record["metrics"] == dict(cm=cm, accuracy=sum(diag)/len(rows),
                correct=sum(diag), correct_by_class=diag, recall=[v/run["test_per_class"] for v in diag],
                ties=ties, silent=silent), "Метрики не согласуются с ответами")


def read_stage(directory, run, ctx, stage):
    path = directory/stage
    receipt = read_json(path/"receipt.json")
    verify_signed(receipt)
    require(receipt["context"] == ctx["record_sha256"]
            and receipt["run"] == run["record_sha256"] and receipt["stage"] == stage,
            "Неверная привязка файлов")
    expected = {"result.json", STATE, "weights.npz"} if stage == "train" else {"result.json"}
    hashes = receipt["hashes"]
    require(set(hashes) == expected, "Неполный комплект")
    for filename, h in hashes.items():
        require(sha((path/filename).read_bytes()) == h, f"Ошибка SHA-256 {path/filename}")
    record = read_json(path/"result.json")
    verify_signed(record)
    require(record["run_sha256"] == run["record_sha256"], "Неверный ID")
    validate_phase(run, record, stage)
    return record, hashes


def inspect_run(directory, run, ctx):
    """Проверяет и незаконченные опыты. Сомнительные файлы блокируют продолжение."""
    if not (directory/"train").exists():
        require(not (directory/"test").exists(), "Тест без обучения")
        return None
    train, hashes = read_stage(directory, run, ctx, "train")
    require(train["checkpoint_sha256"] == hashes[STATE]
            and train["trained_ms"] == 500*len(train["train"]), "Снимок или часы")
    for phase in ("initial", "trained"):
        for key in ("full_state_sha256","rng_state_sha256","weights_sha256"):
            check_hash(train[phase][key], key)
    require(train["initial"]["rng_state_sha256"] != train["trained"]["rng_state_sha256"]
            and train["initial"]["weights_sha256"] != train["trained"]["weights_sha256"],
            "Нет изменений RNG или весов")
    with np.load(directory/"train"/"weights.npz", allow_pickle=False) as z:
        a, b = z["before"], z["after"]
    require(all(w.shape == (30,784) and np.isfinite(w).all() and w.min() >= 0 and
                w.max() <= .05 for w in (a,b)) and np.any(a != b), "Матрицы S1")
    if not (directory/"test").exists():
        return train, a, b
    result, _ = read_stage(directory, run, ctx, "test")
    require(all(result[k] == train[k] for k in train if k != "record_sha256"),
            "Нарушена связь с обучением")
    require(result["final_ms"] == train["trained_ms"]+500*len(result["test"])
            and result["trained"]["weights_sha256"] == result["final"]["weights_sha256"]
            and result["final"]["rng_state_sha256"] != result["trained"]["rng_state_sha256"],
            "Часы, RNG или заморозка")
    for key in ("full_state_sha256","rng_state_sha256","weights_sha256"):
        check_hash(result["final"][key], key)
    return result, a, b


def load_completed(folder, plan):
    if not folder.exists():
        return {}
    verify_signed(plan)
    ctx = context(plan)
    if (folder/"context.json").exists():
        require(read_json(folder/"context.json") == ctx, "Изменились код, окружение или регистрация")
    expected = {r["run_id"] for r in plan["runs"]}
    require(all(p.name in expected for p in folder.iterdir() if p.is_dir()), "Неизвестный опыт")
    done = {}
    for run in plan["runs"]:
        ident = run["run_id"]
        bundle = inspect_run(folder/ident, run, ctx)
        if bundle and "test" in bundle[0]:
            done[ident] = bundle
    return done


def publish(directory, draft, run, ctx, stage, payload, weights=None):
    """Одна публикация — один каталог на том же томе. Черновики не считаются результатом."""
    if weights is not None:
        buf = io.BytesIO()
        np.savez_compressed(buf, before=weights[0], after=weights[1])
        write_new(draft/"weights.npz", buf.getvalue())
    atomic_json(draft/"result.json", signed(payload))
    hashes = {p.name:sha(p.read_bytes()) for p in draft.iterdir()}
    atomic_json(draft/"receipt.json", signed(dict(run=run["record_sha256"], stage=stage,
                context=ctx["record_sha256"], hashes=hashes)))
    require(not (directory/stage).exists(), "Перезапись этапа запрещена")
    draft.rename(directory/stage)


def draft_dir(directory):
    p = directory/(".pending-"+uuid4().hex)
    p.mkdir()
    return p
