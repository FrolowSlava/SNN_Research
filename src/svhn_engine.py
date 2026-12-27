"""Чистый SVHN. Непрерывная пара train/test для одной сети и диагностика пилота.

Импорт этого модуля не запускает Brian2. Входы готовятся координатором.
Две дополнительные группы счётчиков читают спайки, не меняя уравнений.
"""
import os
from pathlib import Path
from time import perf_counter, process_time

from snn_parallel.contracts import require, sha, verify_signed
from snn_parallel.simulation import _check_time, _state_digests


def prepare_inputs(run):
    """Проверить упорядоченные входы до отправки задания в процесс."""
    import numpy as np
    from svhn_data import load_split, preprocess, rates

    verify_signed(run)
    inputs = {}
    for split in ("train", "test"):
        rgb, labels = load_split(split)
        ix = np.asarray(run[split + "_indices"], dtype="<i8")
        n = run[split + "_per_class"]
        require(len(ix) == 3*n and np.all(np.diff(ix) > 0) and
                0 <= ix[0] <= ix[-1] < len(labels), "Нарушен порядок индексов")
        x, y = rgb[ix], labels[ix]
        del rgb, labels
        gray = preprocess(x)
        hz = rates(gray)
        require(y.tolist() == run[split + "_labels"] and
                all((y == d).sum() == n for d in run["classes"]), "Метки")
        values = dict(indices=ix, labels=y, rgb=x, gray=gray, rates=hz)
        require({k: sha(a.tobytes()) for k, a in values.items()} == run[split + "_sha256"],
                "Данные не совпали с манифестом")
        inputs[split] = gray, y
    a, b = [{p.tobytes() for p in inputs[s][0]} for s in ("train", "test")]
    require(not a.intersection(b), "Совпадение содержимого train и test")
    return inputs


def _observe(model, core):
    """Пассивно считать приращения за стимул и за паузу независимо."""
    b2, np = core.b2, core.np
    monitors = (
        b2.SpikeMonitor(model.poisson, record=False, name="svhn_input"),
        model.monitor,
        b2.SpikeMonitor(model.i, record=False, name="svhn_inhibitory"),
    )
    model.network.add(monitors[0], monitors[2])
    original_run = model.network.run
    windows = []

    def counts():
        return [np.asarray(m.count[:], dtype=np.int64).copy() for m in monitors]

    def observed_run(duration, **kwargs):
        # OriginalAntonovModel.present выполняет ровно два вызова Network.run.
        before = counts()
        start = perf_counter()
        original_run(duration, **kwargs)
        elapsed = perf_counter() - start
        pg, e, i = [a-b for a, b in zip(counts(), before)]
        windows.append(dict(ms=float(duration/b2.ms), input=int(pg.sum()),
                            excitatory=int(e.sum()), inhibitory=int(i.sum()),
                            e_counts=e.tolist(), i_counts=i.tolist(),
                            groups=e.reshape(3, 10).sum(axis=1).tolist(), seconds=elapsed))

    model.network.run = observed_run
    return windows


def _collect(windows, run, split, hz):
    """Индексы в разбиении, ответы и временные интервалы по каждому предъявлению."""
    rows = []
    require(len(windows) == 2*len(hz), "Число временных окон")
    for j, image in enumerate(hz):
        stim, rest = windows[2*j:2*j+2]
        require(stim["ms"] == 350 and rest["ms"] == 150 and rest["input"] == 0,
                "Временные окна или частоты в паузе")
        row = dict(index=run[split + "_indices"][j], truth=run[split + "_labels"][j],
                   expected_input=0.35*float(image.sum()), stimulus=stim, rest=rest,
                   seconds=stim.pop("seconds") + rest.pop("seconds"))
        if split == "test":
            groups = stim["groups"]
            row.update(predicted=run["classes"][groups.index(max(groups))],
                       tie=groups.count(max(groups)) > 1, silent=sum(groups) == 0)
        rows.append(row)
    windows.clear()
    return rows


def _weights(model, np):
    # Строка соответствует одному нейрону E, столбец — одному пикселю.
    result = np.full((30, 784), np.nan)
    for k, syn in enumerate(model.s1):
        result[10*k + syn.j[:], syn.i[:]] = syn.w[:]
    require(np.isfinite(result).all() and result.min() >= 0 and result.max() <= .05,
            "Нарушена полнота или диапазон S1")
    return result


def _metrics(model, rows, raw):
    """Второй путь проверки по спайкам, без sklearn."""
    classes = model.classes
    cm = [[0]*3 for _ in range(3)]
    for row, response in zip(rows, model.responses, strict=True):
        t, p = row["truth"], row["predicted"]
        require((t, p, row["stimulus"]["groups"]) == response, "Ответ не совпал со спайками")
        cm[classes.index(t)][classes.index(p)] += 1
    diag = [cm[i][i] for i in range(3)]
    ties, silent = (sum(r[key] for r in rows) for key in ("tie", "silent"))
    acc = sum(diag)/len(rows)
    require(cm == raw["cm"].tolist() and diag == raw["correct_by_class"]
            and acc == raw["accuracy"] and 0 <= silent <= ties <= len(rows)
            and 100*ties/len(rows) == raw["ties_pct"]
            and 100*silent/len(rows) == raw["silence_pct"], "Ошибка метрик")
    return dict(cm=cm, accuracy=acc, correct=sum(diag), correct_by_class=diag,
                recall=[x/sum(line) for x, line in zip(diag, cm)], ties=ties, silent=silent)


def run_experiment(run, inputs, *, checkpoint=None, restore=None):
    """Один непрерывный опыт. При restore выполнить только тест из доверенного снимка."""
    started, cpu = perf_counter(), process_time()
    import psutil
    from snn_parallel import antonov as core
    from svhn_data import rates

    np, b2 = core.np, core.b2
    verify_signed(run)
    require((core.PRESENT_MS, core.REST_MS, core.DT_MS, b2.prefs.codegen.target)
            == (350, 150, 0.1, "numpy"), "Режим симуляции")
    hz = {}
    for split, (gray, labels) in inputs.items():
        hz[split] = rates(gray)
        require(np.array_equal(core.clean_rates(gray), hz[split])
                and hz[split].dtype == np.float32
                and sha(hz[split].tobytes()) == run[split+"_sha256"]["rates"]
                and labels.tolist() == run[split+"_labels"], "Кодирование или метки")
    # Единственная инициализация RNG — внутри конструктора исходной модели.
    model = core.OriginalAntonovModel(run["classes"], run["seed"])
    require((len(model.poisson), len(model.e), len(model.i),
             sum(map(len, model.s1)), len(model.s2), len(model.s3)) ==
            (784, 30, 30, 23520, 30, 870), "Архитектура")
    windows = _observe(model, core)
    before = _weights(model, np)
    result = dict(pid=os.getpid(), run_sha256=run["record_sha256"],
                  initial=_state_digests(model))
    n = len(hz["train"])
    if restore is None:
        t = perf_counter()
        model.train(hz["train"], inputs["train"][1])
        result["train_seconds"] = perf_counter()-t
        result["train"] = _collect(windows, run, "train", hz["train"])
        _check_time(model, n)
        result["trained"] = _state_digests(model)
        if checkpoint is not None:
            path = Path(checkpoint)
            require(not path.exists(), "Снимок уже существует")
            model.network.store(core.CHECKPOINT_PHASE, filename=str(path))
            result["checkpoint_sha256"] = sha(path.read_bytes())
            require(_state_digests(model) == result["trained"], "Сохранение изменило сеть или RNG")
    else:
        path, reference = restore
        require(sha(path.read_bytes()) == reference["checkpoint_sha256"], "SHA-256 снимка")
        t = perf_counter()
        model.network.restore(core.CHECKPOINT_PHASE, filename=str(path), restore_random_state=True)
        result["restore_seconds"] = perf_counter()-t
        _check_time(model, n)
        result["trained"] = _state_digests(model)
        require(result["trained"] == reference["trained"], "Сеть или RNG не восстановлены")
    after = _weights(model, np)
    require((after != before).any(), "Обучение не изменило S1")
    result["trained_ms"] = float(model.network.t / b2.ms)
    # Ни сброса времени, ни переустановки seed перед evaluate.
    t = perf_counter()
    raw = model.evaluate(hz["test"], inputs["test"][1])
    result["test_seconds"] = perf_counter()-t
    _check_time(model, n + len(hz["test"]))
    result["test"] = _collect(windows, run, "test", hz["test"])
    result["metrics"] = _metrics(model, result["test"], raw)
    result["final_ms"] = float(model.network.t / b2.ms)
    result["final"] = _state_digests(model)
    require(result["final"]["weights_sha256"] == result["trained"]["weights_sha256"]
            and np.array_equal(after, _weights(model, np))
            and all(np.all(s.lr1[:] == 0) and np.all(s.lr2[:] == 0) for s in model.s1),
            "Нарушена заморозка весов")
    require(len({result[p]["rng_state_sha256"] for p in ("initial","trained","final")}) == 3,
            "Поток случайных чисел не продвигается")
    result.update(wall_seconds=perf_counter()-started, cpu_seconds=process_time()-cpu,
                  rss_bytes=psutil.Process().memory_info().rss)
    return result, before, after
