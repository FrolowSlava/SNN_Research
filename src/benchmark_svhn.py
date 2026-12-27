"""Короткие технические задачи. Научные записи не передаются в пул."""
import argparse
import random
from statistics import mean

from snn_parallel.resources import limit_threads
if __name__ in ("__main__", "__mp_main__"):
    limit_threads()

import numpy as np
from run_svhn_clean import execute, schedule
from snn_parallel.contracts import read_json, require, signed
from snn_parallel.storage import atomic_json
from svhn_data import load_split
from svhn_plan import _record
from svhn_series import TECH, load_completed, load_science, prepare
from run_svhn_pilot import compare


def technical_plan(data):
    runs = []
    for i in range(12):
        # Свой seed и новая сеть на каждую задачу. По одному примеру каждой цифры.
        seed = 910000 + i
        classes = random.Random(seed).sample(range(10), 3)
        rng = np.random.default_rng(seed+1)
        r = dict(run_id=f"tech-{i+1:02d}", series=0, seed=seed, sample_seed=seed+1,
                 classes=classes, train_per_class=1, test_per_class=1)
        for part in ("train", "test"):
            r[part+"_indices"] = sorted(int(rng.choice(np.flatnonzero(data[part][1]==d)))
                                        for d in classes)
        runs.append(_record(r, data))
    return signed(dict(protocol="benchmark", include_in_scientific_analysis=False,
                       runs=runs, noise=None, series_id="svhn-benchmark01"))


def equivalent(a, b):
    fields = compare(a[0], b[0], restored=False)
    require(all(np.array_equal(x,y) for x,y in zip(a[1:],b[1:])), "Расхождение S1")
    return fields


def forecast(runs, workers, train, test, overhead):
    """Имитируется только очередь длительностей, без вызова модели."""
    lanes = [0.]*workers
    assignment = []
    for r in runs:
        k = lanes.index(min(lanes))
        duration = len(r["train_indices"])*train+len(r["test_indices"])*test+overhead
        assignment.append(dict(id=r["run_id"], lane=k, start=lanes[k], duration=duration))
        lanes[k] += duration
    return dict(seconds=max(lanes), lanes=lanes, assignment=assignment)


def run():
    data = {part:load_split(part) for part in ("train","test")}
    plan = technical_plan(data)
    inputs = prepare(plan, data)
    del data
    TECH.mkdir(parents=True, exist_ok=True)
    file = TECH/"plan.json"
    if not file.exists():
        atomic_json(file, plan)
    require(plan == read_json(file), "Другой технический план")
    series = load_science()
    results, records = {}, {}
    for w in (1, 12):
        path = TECH/f"workers-{w}"
        saved = path/"measurement.json"
        if saved.exists():
            results[str(w)] = read_json(saved)
            records[w] = load_completed(path,plan)
            continue
        state = schedule(path, plan, inputs)
        require(not state["trained"], "Неполный замер. Нужен отдельный каталог")
        measured = execute(path, plan, inputs, w, reverse=(w==12))
        records[w] = load_completed(path,plan)
        timings = list(measured["timings"].values())
        require(len(timings)==len(records[w])==12 and len({t["pid"] for t in timings})==w,
                "Не все рабочие процессы выполнили задачи")
        span = max(t["ended"] for t in timings)-min(t["started"] for t in timings)
        cold = measured["summary"]["elapsed_s"]
        tasks = [bundle[0] for bundle in records[w].values()]
        tr, te = [mean(r[k+"_seconds"] for r in tasks)/3 for k in ("train","test")]
        overhead = mean(t["ended"]-t["started"] for t in timings) - 3*(tr+te)
        projection = forecast(series["runs"], w, tr, te, overhead)
        result = signed(dict(workers=w, tasks=12, presentations=72, measured=measured,
                             active_s=span, wall_s=cold, tasks_min=720/cold,
                             images_s=72/cold, active_images_s=72/span,
                             train_image_s=tr, test_image_s=te, task_overhead_s=overhead,
                             projection=projection, estimated_s=projection["seconds"]+cold-span))
        atomic_json(saved, result)
        results[str(w)] = result
        print(w, "процессов", round(cold,2), "с", flush=True)
    require(set(records[1]) == set(records[12]) and len(records[1]) == 12, "Состав задач")
    same = {k:equivalent(records[1][k], records[12][k]) for k in records[1]}
    comparison = signed(dict(
        results=results, equal=same, plan_hash=plan["record_sha256"],
        speedup=results["1"]["wall_s"]/results["12"]["wall_s"],
        active_speedup=results["1"]["active_s"]/results["12"]["active_s"]))
    atomic_json(TECH/"comparison.json", comparison)
    print("Точное совпадение", len(same), "пар")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", required=True)
    parser.parse_args()
    run()
