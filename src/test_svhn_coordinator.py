"""Проверка остановки, восстановления и брака только в technical/svhn/benchmark01."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

from snn_parallel.resources import limit_threads
if __name__ in ("__main__", "__mp_main__"):
    limit_threads()

from benchmark_svhn import equivalent
from run_svhn_clean import execute, schedule
from snn_parallel.contracts import canonical, read_json, require, sha, signed, verify_signed
from snn_parallel.storage import atomic_json, series_lock
from svhn_series import (SCIENCE, STATE, TECH, load_completed, load_science, prepare,
                         validate_runs)


def rejected(f, errors=(ValueError,)):
    try:
        f()
    except errors as e:
        return str(e)
    raise AssertionError("Проверка не отклонила нарушение")


def main():
    source = TECH/"workers-1"
    plan = read_json(TECH/"plan.json")
    verify_signed(plan)
    report = read_json(TECH/"comparison.json")
    verify_signed(report)
    runs = plan["runs"]
    reference = load_completed(source, plan)
    require(len(reference) == len(report["equal"]) == len(runs) == 12, "Сначала нужен бенчмарк")
    inputs = prepare(plan)
    first, second = [r["run_id"] for r in runs[:2]]
    folder = TECH/"recovery"
    require(not folder.exists(), "Используйте сохранённый результат проверки")
    folder.mkdir()
    tests = {}
    science = load_science()
    tests["unauthorized"] = rejected(lambda: execute(SCIENCE,science,{},1))
    tests["duplicate"] = rejected(lambda: validate_runs(science["runs"] + science["runs"][:1]))
    tests["missing"] = rejected(lambda: schedule(folder,plan,{k:v for k,v in inputs.items() if k != first}))
    with series_lock(folder):
        tests["duplicate_coordinator"] = rejected(
            lambda: execute(folder,plan,inputs,1), (RuntimeError,))
    # Эмуляция десяти уже выполненных задач без нового обучения.
    for r in runs[2:]:
        shutil.copytree(source/r["run_id"], folder/r["run_id"])
    a = execute(folder,plan,inputs,1,interrupt_training=True)
    require(a["phase"] == "stopped" and len(a["skipped"]) == 10 and
            (folder/first/"train"/STATE).is_file() and not (folder/first/"test").exists()
            and not (folder/second).exists(), "Остановка на границе обучения")
    state_hash = sha((folder/first/"train"/STATE).read_bytes())
    # Обрыв записи журнала и незавершённый временный каталог.
    with (folder/"events.jsonl").open("ab") as f:
        f.write(b'{"partial":')
    (folder/first/".pending-emulation").mkdir()
    b = execute(folder,plan,inputs,1,interrupt_completed=True)
    require(b["phase"] == "stopped" and b["resumed"] == [first]
            and not (folder/second).exists() and len(b["skipped"]) == 10,
            "SIGINT не остановил выдачу")
    require(sha((folder/first/"train"/STATE).read_bytes()) == state_hash,"Повторное обучение")
    actual = load_completed(folder,plan)[first]
    tests["exact_resume"] = equivalent(reference[first],actual)
    require(actual[0]["restored"] and actual[0]["pid"] != actual[0]["train_pid"],"Нет восстановления")
    # Имитация публикации последнего теста перед аварией координатора.
    shutil.copytree(source/second,folder/second)
    c = execute(folder,plan,inputs,1)
    require(c["phase"] == "complete" and len(c["skipped"]) == 12 and not c["timings"],
            "Не пропущены готовые опыты")
    journal = [json.loads(line) for line in (folder/"events.jsonl").read_bytes().splitlines()]
    confirmations = [ev["run_id"] for ev in journal if ev["event"] == "verified_on_disk"]
    require(len(confirmations) == len(set(confirmations)) == 12, "События подтверждения")
    # Портим только временные копии технического опыта.
    with tempfile.TemporaryDirectory(dir=TECH) as temp:
        sandbox = Path(temp)
        shutil.copytree(folder/first, sandbox/first)
        sample = sandbox/first
        for key, path in (("bad_sha",sample/"test"/"result.json"),
                          ("bad_state",sample/"train"/STATE), ("bad_weights",sample/"train"/"weights.npz")):
            raw = path.read_bytes()
            path.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
            tests[key] = rejected(lambda:load_completed(sandbox,plan)).split(str(sandbox))[0].strip()
            path.write_bytes(raw)
        record, receipt = sample/"test"/"result.json",sample/"test"/"receipt.json"
        payload = read_json(record)
        payload.pop("record_sha256")
        payload["metrics"]["correct"] += 1
        record.write_bytes(canonical(signed(payload)))
        stamp = read_json(receipt)
        stamp.pop("record_sha256")
        stamp["hashes"]["result.json"] = sha(record.read_bytes())
        receipt.write_bytes(canonical(signed(stamp)))
        tests["bad_metric_rehashed"] = rejected(lambda:load_completed(sandbox,plan))
    atomic_json(TECH/"checks.json", signed(dict(verified=True, checks=tests,
        phases=[r["phase"] for r in (a,b,c)], skipped=[len(r["skipped"]) for r in (a,b,c)],
        confirmations=len(confirmations), restored=first, checkpoint_sha256=state_hash,
        timings=[a,b,c])))
    print("Технические проверки завершены", list(tests))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-resume",action="store_true",required=True)
    parser.parse_args()
    main()
