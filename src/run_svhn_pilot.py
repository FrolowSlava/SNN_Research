"""Пилот SVHN. Без флага --execute только верификация. Научный план не исполняется."""
import argparse
import multiprocessing as mp
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from snn_parallel.contracts import read_json, require, sha, signed, verify_signed
from snn_parallel.resources import ResourceMonitor, limit_threads
from snn_parallel.storage import atomic_json, series_lock
from svhn_engine import prepare_inputs, run_experiment


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "technical/svhn/pilot01"
STATE = PILOT / "post_training.brian2"


def pilot_record():
    plan = read_json(PILOT / "plan.json")
    verify_signed(plan)
    require(plan["protocol"] == "technical_pilot" and plan["execution_authorized"] is True
            and not plan["include_in_scientific_analysis"] and plan["noise"] is None
            and plan["series_id"] == "svhn-pilot01" and len(plan["runs"]) == 1, "Только пилот")
    run = plan["runs"][0]
    verify_signed(run)
    require(run["seed"] == 12065 and run["classes"] == [9, 1, 4]
            and run["train_per_class"] == run["test_per_class"] == 3, "Конфигурация пилота")
    for path, digest in plan["files_sha256"].items():
        require(sha((ROOT / path).read_bytes()) == digest, f"Изменён {path}")
    return run


@contextmanager
def sampling(samples):
    stop = threading.Event()

    def loop():
        monitor = ResourceMonitor()
        while not stop.wait(.5):
            samples.append(monitor.sample())
        samples.append(monitor.sample())

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join()


def compare(a, b, *, restored):
    """Сравниваем все детерминированные поля отдельно от длительностей и PID."""
    fields = ["run_sha256", "initial", "trained", "trained_ms", "test",
              "final", "final_ms", "metrics"]
    if not restored:
        fields.append("train")

    def scientific(record, key):
        if key in ("train", "test"):
            return [{k: v for k, v in r.items() if k != "seconds"} for r in record[key]]
        return record[key]

    for key in fields:
        require(scientific(a, key) == scientific(b, key), f"Не совпало поле {key}")
    return fields


def publish(name, result):
    path = PILOT / name
    atomic_json(path, signed(result))
    saved = read_json(path)
    verify_signed(saved)
    require(saved == signed(result), "Расхождение после сохранения")


def execute(run, inputs):
    import numpy as np
    names = ("direct.json", "repeat.json", "restore.json", "weights.npz",
             "post_training.brian2", "telemetry.json", "verification.json")
    require(not any((PILOT / name).exists() for name in names), "Повторная запись запрещена")
    epoch = perf_counter()
    samples = []
    with sampling(samples):
        direct, before, after = run_experiment(run, inputs, checkpoint=STATE)
        publish("direct.json", direct)
        with (PILOT / "weights.npz").open("xb") as f:
            np.savez_compressed(f, before=before, after=after)
        pool_start = perf_counter()
        # Два независимых технических маршрута с одними и теми же данными.
        with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn"),
                                 initializer=limit_threads) as pool:
            b = pool.submit(run_experiment, run, inputs)
            c = pool.submit(run_experiment, run, inputs, restore=(STATE, direct))
            checks = {}
            pids = [direct["pid"]]
            for label, job in (("repeat", b), ("restore", c)):
                result, w0, w1 = job.result()
                publish(label+".json", result)
                pids.append(result["pid"])
                checks[label] = compare(direct, result, restored=label == "restore")
                require(np.array_equal(before, w0) and np.array_equal(after, w1),
                        "Не совпали веса")
        pool_seconds = perf_counter()-pool_start
    elapsed = perf_counter()-epoch
    require(len(set(pids)) == 3, "Ожидались два отдельных процесса помимо координатора")
    require(sha(STATE.read_bytes()) == direct["checkpoint_sha256"], "Снимок изменён")
    publish("telemetry.json", {"interval_s": .5, "samples": samples})
    paths = [PILOT / f for f in (*names[:-1], "plan.json", "data.json")]
    paths.extend([Path(__file__).resolve(), ROOT/"src/svhn_engine.py",
                  ROOT/"src/snn_parallel/simulation.py", ROOT/"src/snn_parallel/resources.py",
                  ROOT/"src/snn_parallel/storage.py", ROOT/"src/snn_parallel/contracts.py"])
    publish("verification.json", dict(
        verified=True, checks=checks, workers=2, pids=pids, logical_cpus=os.cpu_count(),
        pool_seconds=pool_seconds, elapsed_seconds=elapsed, weights_exact=True,
        sampled_peak_tree_rss=max(s["tree_rss_bytes"] or 0 for s in samples),
        hashes={p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in paths},
    ))


def verify_files(root=ROOT):
    """Только JSON и хеши, без импорта Brian2 и десериализации checkpoint."""
    folder = root/"technical/svhn/pilot01"
    v = read_json(folder/"verification.json")
    verify_signed(v)
    require(v["verified"] and v["weights_exact"], "Пилот не завершён")
    for name, digest in v["hashes"].items():
        require(sha((root/name).read_bytes()) == digest, f"Изменён {name}")
    records = [read_json(folder/(name+".json")) for name in ("direct", "repeat", "restore")]
    for record in records:
        verify_signed(record)
    for record, mode in zip(records[1:], ("repeat", "restore")):
        require(compare(records[0], record, restored=mode=="restore") == v["checks"][mode],
                "Неполная проверка")
    return v, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="однократный технический пилот")
    args = parser.parse_args()
    limit_threads()
    run = pilot_record()
    if args.execute:
        with series_lock(PILOT):
            execute(run, prepare_inputs(run))
    if (PILOT / "verification.json").is_file():
        v, rows = verify_files()
        print("Проверены пилот, повтор и восстановление", rows[0]["metrics"],
              round(v["elapsed_seconds"], 2), "с")
    else:
        prepare_inputs(run)
        print("Проверены входы пилота", run["classes"], "seed", run["seed"])


if __name__ == "__main__":
    main()
