"""Сверка HOG-SNN на основе rgb_storage. Публикация общая с базовой серией."""
import math
import numpy as np
from snn_parallel.contracts import check_hash, read_json, require, sha, verify_signed
from svhn_series import draft_dir, publish, STATE
from hog_plan import context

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
                abs(row["expected_input"]-1155)<1e-8, "Окно")
        for name, ms in (("stimulus",350), ("rest",150)):
            w = row[name]
            require(w["ms"] == ms and type(w["input"]) is int and
                    0 <= w["input"] <= (3500*run["dimension"] if ms == 350 else 0), "Спайки на входе")
            for key, total in (("e_counts","excitatory"), ("i_counts","inhibitory")):
                counts = w[key]
                require(len(counts) == 30 and all(type(v) is int and v >= 0 for v in counts)
                        and sum(counts) == w[total], "Счётчики нейронов")
            require(w["groups"] == [sum(w["e_counts"][k:k+10]) for k in (0,10,20)], "Группы")
        if part == "test":
            require(len(row["drive"])==3 and all(0<=v<=57.750001 for v in row["drive"]),"Прямой вход")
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
    require(all(w.shape == (30,run["dimension"]) and np.isfinite(w).all() and w.min() >= 0 and
                w.max() <= .05 for w in (a,b)) and np.any(a != b), "Матрицы S1")
    history=train["history"]
    require(len(history)==len(train["train"]) and
            np.array_equal(b.sum(1),history[-1]["sums"]),"История S1")
    for item in history:
        require(len(item["drive"])==3 and len(item["sums"])==30 and
                ("normalization" in item)==(run["mode"]=="C"),"Режим регуляризации")
        if "normalization" in item:
            for z,t in zip(item["normalization"],item["sums"],strict=True):
                require(z["feasible"]==(z["support"]>=162) and
                        abs(t-min(8.1,.05*z["support"]))<1e-10 and
                        abs(t-8.1-z["error"])<1e-10 and 0<=z["saturated"]<=1 and
                        0<=z["changed"]<=z["support"]<=324,"Регуляризация S1")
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
