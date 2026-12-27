"""Координатор внутренней валидации RGB SVHN. По умолчанию только пассивная проверка."""
import argparse
import gc
import json
import multiprocessing as mp
import os
import signal
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from uuid import uuid4

from snn_parallel.resources import limit_threads
if __name__ in ("__main__", "__mp_main__"):
    limit_threads()

import numpy as np
from snn_parallel.contracts import canonical, read_json, require, sha, verify_signed
from snn_parallel.simulation import _check_time, _state_digests
from snn_parallel.storage import atomic_json, series_lock
from svhn_engine import _collect, _metrics, _observe
from rgb_plan import (SCIENCE, TECH, MANIFEST, context, load_science, prepare, validate_runs, rates)
from rgb_storage import STATE, draft_dir, inspect_run, load_completed, publish
from svhn_telemetry import Telemetry


def _weights(model, np):
    # Строка соответствует одному нейрону E, столбец — одному пикселю.
    result = np.full((30, 3072), np.nan)
    for k, syn in enumerate(model.s1):
        result[10*k + syn.j[:], syn.i[:]] = syn.w[:]
    require(np.isfinite(result).all() and result.min() >= 0 and result.max() <= .05,
            "Нарушена полнота или диапазон S1")
    return result


def initialize(barrier):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    limit_threads()
    from snn_parallel import antonov  # Импорт только внутри запущенного процесса.
    if barrier is not None:
        barrier.wait(timeout=120)


def _compute(directory, run, inputs, ctx, stop_after_train=False):
    """Один процесс выполняет один опыт целиком. Между опытами новая сеть."""
    from snn_parallel import antonov as core
    from rgb_model import RGBModel
    gc.collect()
    started = time.perf_counter()
    verify_signed(run)
    verify_signed(ctx)
    require(directory.name == run["run_id"], "Путь опыта")
    hz = {}
    for part in ("train", "test"):
        g, y = inputs[part]
        hz[part] = rates(g, run["alpha"])
        require(sha(hz[part].tobytes()) == run[part+"_sha256"]["rates"]
                and np.array_equal(g.reshape(len(g),3072).astype(float)*run["alpha"]/4, hz[part])
                and y.tolist() == run[part+"_labels"], "Входы рабочего процесса")
    with series_lock(directory):
        prior = inspect_run(directory, run, ctx)
        require(prior is None or "test" not in prior[0], "Опыт уже закончен")
        model = RGBModel(run["classes"], run["seed"])
        require((len(model.poisson),len(model.e),len(model.i),sum(map(len,model.s1)),len(model.s2),len(model.s3))
                == (3072,30,30,92160,30,870),"Архитектура RGB")
        windows = _observe(model, core)
        before = _weights(model, np)
        initial = _state_digests(model)
        n = len(hz["train"])
        if prior is None:
            t = time.perf_counter()
            model.train(hz["train"], inputs["train"][1])
            train_s = time.perf_counter()-t
            _check_time(model, n)
            after = _weights(model, np)
            trained = _state_digests(model)
            draft = draft_dir(directory)
            path = draft/STATE
            model.network.store(core.CHECKPOINT_PHASE, filename=str(path))
            with path.open("r+b") as f:
                os.fsync(f.fileno())
            payload = dict(run_sha256=run["record_sha256"], initial=initial, trained=trained,
                           checkpoint_sha256=sha(path.read_bytes()), trained_ms=n*500,
                           train_seconds=train_s, train_pid=os.getpid(),
                           train=_collect(windows, run, "train", hz["train"]))
            publish(directory, draft, run, ctx, "train", payload, (before,after))
            prior = inspect_run(directory, run, ctx)
            resumed = False
        else:
            # Восстановить RNG вместе с очередями и часами до перехода в тест.
            model.network.restore(core.CHECKPOINT_PHASE, filename=str(directory/"train"/STATE),
                                  restore_random_state=True)
            resumed = True
        train, a, b = prior
        _check_time(model, n)
        require(initial == train["initial"] and _state_digests(model) == train["trained"]
                and np.array_equal(a,before) and np.array_equal(b,_weights(model,np)),
                "Нарушена непрерывность состояния или RNG")
        if stop_after_train:
            require(ctx["protocol"] == "benchmark", "Только техническое прерывание")
            return dict(pid=os.getpid(), trained_only=True)
        # Никакого повторного seed и сброса времени перед тестом.
        t = time.perf_counter()
        raw = model.evaluate(hz["test"], inputs["test"][1])
        test_s = time.perf_counter()-t
        count = n + len(hz["test"])
        _check_time(model, count)
        test = _collect(windows, run, "test", hz["test"])
        final = _state_digests(model)
        require(final["weights_sha256"] == train["trained"]["weights_sha256"]
                and all(np.all(s.lr1[:]==0) and np.all(s.lr2[:]==0) for s in model.s1),
                "Веса не заморожены")
        result = {k:v for k,v in train.items() if k != "record_sha256"}
        result.update(test=test, test_seconds=test_s, pid=os.getpid(), restored=resumed,
                      metrics=_metrics(model,test,raw), final_ms=500*count, final=final)
        publish(directory, draft_dir(directory), run, ctx, "test", result)
    return dict(pid=os.getpid(), restored=resumed, started=started, ended=time.perf_counter())


def schedule(folder, plan, inputs):
    """Сверка плана с диском. Сбой проверки блокирует выдачу задач."""
    verify_signed(plan)
    validate_runs(plan["runs"])
    require(set(inputs) == {r["run_id"] for r in plan["runs"]}, "Пропуск или лишняя задача")
    done = load_completed(folder, plan)
    ids = [r["run_id"] for r in plan["runs"]]
    trained = [k for k in ids if (folder/k/"train").exists()]
    todo = [k for k in ids if k not in done]
    require(len(done)+len(todo) == len(ids), "Число задач")
    confirmed = set()
    journal = folder/"events.jsonl"
    if journal.exists():
        for line in journal.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                continue  # Только незавершённый хвост при аварийной остановке.
            event = json.loads(line)
            if event["event"] == "verified_on_disk":
                confirmed.add(event["run_id"])
                require(event["run_id"] in done and
                        done[event["run_id"]][0]["record_sha256"] == event["hash"],
                        "Утерян ранее подтверждённый результат")
    if plan["protocol"]=="validation":
        starts={}
        for r in plan["runs"]:
            if r["run_id"] in trained:
                init=read_json(folder/r["run_id"]/"train/result.json")["initial"]
                require(starts.setdefault(r["block"],init)==init,"Разные начальные состояния")
    return dict(total=len(ids), completed=list(done), trained=trained,
                pending=todo, unlogged=sorted(set(done)-confirmed), resume_test=[k for k in todo if k in trained])


def execute(folder, plan, inputs, workers, *, authorization=None, reverse=False,
            interrupt_training=False, interrupt_completed=False):
    """Ограниченная очередь, остановка выдачи и ожидание уже выданных задач."""
    tech = plan["protocol"] == "benchmark"
    if tech:
        require(folder.resolve().is_relative_to(TECH.resolve()) and
                all(r["run_id"].startswith("tech-") for r in plan["runs"])
                and plan["include_in_scientific_analysis"] is False, "Изоляция бенчмарка")
    else:
        require(folder == SCIENCE and authorization == sha(MANIFEST.read_bytes()) and plan == load_science()
                and not (reverse or interrupt_training or interrupt_completed), "Нет явного допуска")
    require(1 <= workers <= 9, "Число процессов")
    ctx = context(plan)
    session = uuid4().hex
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    def log(event, **info):
        with (folder/"events.jsonl").open("ab") as f:
            f.write(canonical(dict(event=event, session=session, utc=utc(), **info))+b"\n")
            f.flush()
            os.fsync(f.fileno())

    def status(phase, **info):
        atomic_json(folder/"status.json", dict(phase=phase, session=session, utc=utc(),
            pid=os.getpid(), workers=workers, total=len(by_id), completed=len(completed),
            trained=sum((folder/k/"train").is_dir() for k in by_id),
            remaining=len(by_id)-len(completed), active=list(active.values()),
            resources=meter.latest(), **info), mutable=True)

    def verify_task(ident, recovered=False):
        record = inspect_run(folder/ident, by_id[ident], ctx)
        require(record and "test" in record[0], "Неполный тест")
        if not tech:
            for prev in completed:
                if by_id[prev]["block"]==by_id[ident]["block"]:
                    other=read_json(folder/prev/"train/result.json")
                    require(record[0]["initial"]==other["initial"],"Разная инициализация внутри блока")
        completed.add(ident)
        log("verified_on_disk", run_id=ident, recovered=recovered, hash=record[0]["record_sha256"])

    with series_lock(folder):
        # Сохранить оборванную строку при обрыве записи в журнал.
        journal = folder/"events.jsonl"
        if journal.exists() and not journal.read_bytes().endswith(b"\n"):
            lines = journal.read_bytes()
            if lines:
                with journal.open("rb+") as f:
                    pos = lines.rfind(b"\n")+1
                    atomic_json(folder/f"tail-{session}.json", {"hex":lines[pos:].hex()})
                    f.truncate(pos)
        by_id = {r["run_id"]:r for r in plan["runs"]}
        completed, active, timings, errors = set(), {}, {}, []
        meter = Telemetry()
        try:
            state = schedule(folder, plan, inputs)
            if not (folder/"context.json").exists():
                atomic_json(folder/"context.json", ctx)
        except Exception as exc:
            log("preflight_error", error=str(exc))
            atomic_json(folder/"status.json", dict(phase="error", session=session, utc=utc(),
                        pid=os.getpid(), error=str(exc), active=[]), mutable=True)
            raise
        completed.update(state["completed"])
        queue = list(reversed(state["pending"])) if reverse else state["pending"].copy()
        log("start", workers=workers, registration=plan["record_sha256"], skipped=sorted(completed),
            authorization=authorization, queue=queue, resume_test=state["resume_test"])
        for ident in state["unlogged"]:
            verify_task(ident, recovered=True)
        mpctx = mp.get_context("spawn")
        barrier = mpctx.Barrier(workers) if tech and len(queue) >= workers else None
        old = signal.signal(signal.SIGINT, stop)
        try:
            with meter:
                status("running")
                with ProcessPoolExecutor(max_workers=workers, mp_context=mpctx,
                        initializer=initialize, initargs=(barrier,)) as pool:
                    while active or queue:
                        if (folder/("stop-"+session)).exists():
                            stop()
                        ram = meter.latest().get("available_mib")
                        if ram is not None and ram < 1024 and not stopping:
                            errors.append("Осталось менее 1 ГиБ доступной памяти")
                            stop()
                        while queue and not stopping and len(active)<workers:
                            ident = queue.pop(0)
                            future = pool.submit(_compute, folder/ident, by_id[ident],
                                                 inputs[ident], ctx, interrupt_training)
                            active[future] = ident
                            log("submitted",run_id=ident)
                        status("draining" if stopping else "running")
                        if not active:
                            break
                        ready, _ = wait(active, timeout=3, return_when=FIRST_COMPLETED)
                        for future in ready:
                            ident = active.pop(future)
                            try:
                                timing = future.result()
                                if timing.get("trained_only"):
                                    log("interrupted_after_training",run_id=ident)
                                    stop()
                                else:
                                    timings[ident] = timing
                                    verify_task(ident)
                                    if interrupt_completed:
                                        signal.raise_signal(signal.SIGINT)
                            except Exception as exc:
                                errors.append(f"{ident} {exc!r}")
                                log("worker_error", run_id=ident, error=repr(exc))
                                stop()
            summary = meter.summary()
            atomic_json(folder/f"resources-{session}.json",dict(summary=summary,samples=meter.samples))
            if errors:
                raise RuntimeError(" | ".join(errors))
            verified = schedule(folder, plan, inputs)
            require(set(verified["completed"]) == completed, "Итоговая проверка")
            phase = "complete" if not verified["pending"] else "stopped"
            require(phase == "complete" or stopping, "Незапланированная остановка")
            status(phase, summary=summary)
            log(phase, completed=len(completed), elapsed_s=summary["elapsed_s"])
            return dict(session=session, phase=phase, timings=timings, summary=summary,
                        skipped=state["completed"], resumed=state["resume_test"])
        except BaseException as exc:
            active.clear()
            log("error", error=repr(exc))
            status("error", error=repr(exc))
            raise
        finally:
            signal.signal(signal.SIGINT, old)


def utc():
    return datetime.now(timezone.utc).isoformat()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    opts=parser.add_mutually_exclusive_group()
    opts.add_argument("--dry-run", action="store_true")
    opts.add_argument("--execute", action="store_true")
    opts.add_argument("--stop", action="store_true")
    parser.add_argument("--workers",type=int)
    parser.add_argument("--authorize")
    args=parser.parse_args()
    if args.stop:
        state=read_json(SCIENCE/"status.json")
        require(state["phase"] in ("running","draining"),"Нет активного запуска")
        (SCIENCE/("stop-"+state["session"])).touch(exist_ok=True)
        return
    plan=load_science()
    inputs=prepare(plan)
    state=schedule(SCIENCE,plan,inputs)
    print(json.dumps(state,ensure_ascii=False),flush=True)
    if args.execute and state["pending"]:
        require(args.workers is not None and args.authorize==sha(MANIFEST.read_bytes()),"Нужен SHA регистрации")
        result=execute(SCIENCE,plan,inputs,args.workers,authorization=args.authorize)
        print(result["phase"],result["summary"])

if __name__=="__main__":
    main()
