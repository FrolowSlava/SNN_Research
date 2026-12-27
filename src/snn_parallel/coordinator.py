"""Планирование серия → сеть → целый проход. Публикация только в родителе."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import platform
import signal
import threading
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from . import contracts
from .contracts import (
    MANIFEST_SHA, bundle_paths, condition_key, digest, inspect_series,
    load_manifest, read_json, require, sha, validate_metadata, verify_sources,
    verify_bundle,
)
from .resources import ResourceMonitor, limit_threads
from .local_monitor import ThermalZone
from .storage import atomic_json, publish, recover, series_lock

WORKERS = (1, 2, 4, 8, 12, 18)


@dataclass(frozen=True)
class Job:
    run_id: int
    # None означает одно обучение, иначе один проход по 300 изображениям.
    condition_id: str | None = None


def runtime_info(m):
    """Чтение версий пакетов без импорта Brian2 и численных модулей."""
    ref = m["sources"]["reference_runtime"]
    versions = {"python": platform.python_version(),
                **{k: version(k) for k in ("brian2", "numpy", "scikit-learn")}}
    for k, actual in versions.items():
        expected = m["sources"]["reference_scikit_learn"] if k == "scikit-learn" else ref[k]
        require(actual == expected, f"Версия {k} = {actual}, ожидается {expected}")
    path = Path(__file__).resolve().parent
    files = {f: sha((path / f).read_bytes()) for f in
             ("antonov.py", "simulation.py", "contracts.py", "resources.py")}
    return dict(**versions, codegen="numpy", platform=platform.system(),
                modules=files, code_sha256=digest(files))


def counts(m, done, trained):
    per_run = {str(r["run_id"]): sum(key in done for key in r["condition_keys"])
               for r in m["runs"]}
    pending = [i for i in m["new_run_ids"] if i not in trained]
    remaining = sum(len(r["condition_keys"]) - per_run[str(r["run_id"])] for r in m["runs"])
    return dict(series_id=m["series_id"], manifest_sha256=MANIFEST_SHA,
                completed_runs=sum(v == 25 for v in per_run.values()),
                pending_trainings=len(pending), pending_training_ids=pending,
                completed_passes=sum(per_run.values()), completed_by_run=per_run,
                pending_passes=remaining, pending_presentations=300 * remaining)


def dry_run(root):
    m = load_manifest(root)
    verify_sources(root, m)
    runtime = runtime_info(m)
    rows, states, _ = inspect_series(root, m, passive=False, runtime=runtime)
    # Не превращать потенциально восстановимый комплект в новую задачу.
    for run in m["runs"][1:]:
        for condition in [None, *m["conditions_per_run"]]:
            target, _ = bundle_paths(root, run, condition)
            require(not target.with_name("." + target.name + ".pending").exists(),
                    f"Нужна проверка прерванной публикации {target}. Dry-run только читает.")
    return counts(m, rows, states)


def _init_worker():
    limit_threads()
    # Остановка по Ctrl+C принадлежит координатору. Довести выданные задачи до конца.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = mp.parent_process()
    if parent is not None:
        # При аварийной гибели родителя результат некому публиковать. Следим
        # только за собственным родителем, без поиска или остановки чужих PID.
        def watch_parent():
            parent.join()
            os._exit(1)

        threading.Thread(target=watch_parent, daemon=True).start()


def _compute(root, job, runtime, expected_record):
    """Вход рабочего процесса. Пул и модель при импорте CLI не создаются."""
    m = load_manifest(root)
    require(runtime == runtime_info(m), "Среда рабочего процесса изменилась")
    require(job.run_id in m["new_run_ids"], "Запрещённое обучение или тест")
    run = m["runs"][job.run_id - 1]
    target, receipt = bundle_paths(root, run)
    from . import simulation

    if job.condition_id is None:
        require(expected_record is None and not target.exists() and not receipt.exists(),
                "Состояние уже существует")
        return simulation.train(root, m, run)
    condition = next(c for c in m["conditions_per_run"] if c["condition_id"] == job.condition_id)
    meta = read_json(target / "metadata.json")
    validate_metadata(m, run, meta, runtime)
    require(meta["record_sha256"] == expected_record
            and read_json(receipt) == {"record_sha256": expected_record},
            "Изменилось зарегистрированное состояние")
    return simulation.evaluate(root, m, run, condition, target / "state.brian2", meta)


def _dispatch(root, m, runtime, workers, rows, states, fields, log, status, stop, worker):
    """Только готовые зависимости. Не выдавать одну задачу дважды за сессию."""
    conditions = {c["condition_id"]: c for c in m["conditions_per_run"]}
    ready = deque(Job(i) for i in m["new_run_ids"] if i not in states)
    done = set(rows)
    issued, active = set(), {}
    failure = None
    checked_passes = set()

    def check_published(run, record, condition=None):
        # Re-read the published files and receipt before accepting the first
        # checkpoint and the first completed pass of each network in this session.
        target, receipt = bundle_paths(root, run, condition)
        metadata = states[run["run_id"]] if condition else None
        saved = verify_bundle(target, m, run, condition, metadata, runtime=runtime,
                              truth=contracts.test_labels(root, m, run) if condition else None)
        require(saved == record and read_json(receipt) == {"record_sha256": record["record_sha256"]},
                f"Ошибка повторной проверки {target}")
        report(log, "verified_on_disk", run_id=run["run_id"], bundle=target.name,
               record_sha256=record["record_sha256"])

    def report(callback, *args, **kwargs):
        # Даже при ошибке телеметрии надо принять ответы уже работающих процессов.
        nonlocal failure
        try:
            callback(*args, **kwargs)
        except Exception as exc:
            failure = failure or exc

    def enqueue_tests(run):
        ready.extend(Job(run["run_id"], cid) for cid, c in conditions.items()
                     if condition_key(run, c) not in done)

    for run in m["runs"][1:]:
        if run["run_id"] in states:
            enqueue_tests(run)

    if not ready:
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=_init_worker) as pool:
        while ready or active:
            while ready and len(active) < workers and not stop() and failure is None:
                job = ready.popleft()
                require(job not in issued and job.run_id in m["new_run_ids"], "Конфликт задачи")
                issued.add(job)
                expected = states[job.run_id]["record_sha256"] if job.condition_id else None
                try:
                    future = pool.submit(worker, root, job, runtime, expected)
                except Exception as exc:
                    failure = exc
                    report(log, "submission_error", job=asdict(job), traceback=traceback.format_exc())
                    break
                active[future] = job
                report(log, "submitted", job=asdict(job))
            if not active:
                break
            report(status, "draining" if stop() or failure else "running", done, states, active.values())
            finished, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
            for future in finished:
                job = active.pop(future)
                run = m["runs"][job.run_id - 1]
                try:
                    value = future.result()
                    if job.condition_id is None:
                        record = publish(root, m, run, runtime, fields, value)
                        check_published(run, record)
                        states[job.run_id] = record
                        enqueue_tests(run)
                    else:
                        condition = conditions[job.condition_id]
                        record = publish(root, m, run, runtime, fields, value, condition,
                                         states[job.run_id])
                        if job.run_id not in checked_passes:
                            check_published(run, record, condition)
                            checked_passes.add(job.run_id)
                        done.add(condition_key(run, condition))
                    report(log, "published", job=asdict(job), record_sha256=record["record_sha256"])
                except Exception as exc:
                    failure = failure or exc
                    report(log, "job_error", job=asdict(job), traceback=traceback.format_exc())
    if failure is not None:
        report(status, "draining", done, states)
        raise RuntimeError(f"Ошибка задачи. {failure}") from failure


def _utc():
    return datetime.now(timezone.utc).isoformat()


def execute(root, series_id, workers, *, worker=_compute):
    m = load_manifest(root)
    require(series_id == m["series_id"], "Укажите точный идентификатор утверждённой серии")
    require(workers in WORKERS, "Недопустимое число процессов")
    directory = root / "checkpoints" / series_id
    require(directory.resolve() == root.resolve() / "checkpoints" / series_id,
            "Недопустимый путь координатора")
    limit_threads()
    with series_lock(directory):
        session = uuid4().hex
        logfile = directory / f"events-{session}.jsonl"
        monitor = ResourceMonitor()
        thermal = ThermalZone()
        stop_file = directory / f"stop-{session}.request"
        stopping = False
        initial_tests = initial_trainings = 0
        start = time.monotonic()
        current = {}
        stamp = dict(session=session, series_id=series_id, manifest_sha256=MANIFEST_SHA,
                     workers=workers, pid=os.getpid(), log=logfile.name)

        def log(event, **data):
            entry = dict(utc=_utc(), event=event, **data)
            with logfile.open("a", encoding="utf-8") as out:
                out.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
            if event != "sample":
                try:
                    print(entry["utc"], event, data.get("job", ""), flush=True)
                except (OSError, ValueError):
                    pass  # Потеря консольного вывода не прерывает запись в файлы.

        def stop_requested():
            nonlocal stopping
            if not stopping and stop_file.is_file():
                stopping = True
                log("stop_requested", marker=stop_file.name)
            return stopping

        def status(phase, done, states, active=()):
            nonlocal current
            elapsed = time.monotonic() - start
            tests = len(done) - initial_tests
            trained = len(states) - initial_trainings
            current = dict(**counts(m, done, states), phase=phase, utc=_utc(),
                           active=[asdict(job) for job in active], resources=monitor.sample(),
                           elapsed_seconds=elapsed, session_passes=tests, session_trainings=trained,
                           test_images_per_second=300 * tests / elapsed if elapsed else None,
                           passes_per_hour=3600 * tests / elapsed if elapsed else None)
            current.update(stamp)
            current["thermal"] = thermal.sample() if worker is _compute else None
            current["stop_file"] = stop_file.name
            atomic_json(directory / "status.json", current, mutable=True)
            log("sample", status=current)

        def interrupt(signum, frame):
            nonlocal stopping
            stopping = True

        previous = signal.signal(signal.SIGINT, interrupt)
        try:
            log("started", **stamp)
            verify_sources(root, m)
            runtime = runtime_info(m)
            log("runtime", runtime=runtime)
            # До восстановления проверяем уже видимые файлы и доверенный опыт № 1.
            _, _, existing_fields = inspect_series(root, m, passive=False, runtime=runtime)
            recover(root, m, runtime, log, fields=existing_fields)
            rows, states, fields = inspect_series(root, m, passive=False, runtime=runtime)
            initial_tests, initial_trainings = len(rows), len(states)
            status("ready", rows, states)
            _dispatch(root, m, runtime, workers, rows, states, fields, log, status,
                      stop_requested, worker)
            rows, states, _ = inspect_series(root, m, passive=False, runtime=runtime)
            complete = counts(m, rows, states)["completed_runs"] == 5
            require(complete or stopping, "Очередь исчерпана при неполной серии")
            status("complete" if complete else "interrupted", rows, states)
            log(current["phase"], passes=len(rows))
            return current
        except BaseException as exc:
            log("failed", traceback=traceback.format_exc())
            # При отказе прогресс относится к последнему снимку. Источник истины — сами файлы.
            failure = dict(current or stamp, phase="failed", utc=_utc(), error=str(exc), active=[])
            atomic_json(directory / "status.json", failure, mutable=True)
            raise
        finally:
            signal.signal(signal.SIGINT, previous)
