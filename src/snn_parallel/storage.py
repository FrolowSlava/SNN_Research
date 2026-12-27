"""Публикация комплектов одним координатором под блокировкой серии."""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .contracts import (
    STATE_HASHES, bundle_paths, canonical, check_fields, digest, immutable_settings,
    read_json, require, result_context, sha, signed, test_labels, verify_bundle,
)


@contextmanager
def series_lock(directory):
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / ".series.lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            acquire = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            acquire = lambda: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(stream, fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as exc:
            raise RuntimeError("Уже работает координатор или недоступна блокировка серии") from exc
        try:
            yield
        finally:
            stream.seek(0)
            release()


def write_new(path: Path, data: bytes):
    with path.open("xb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())


def atomic_json(path, data, *, mutable=False):
    """Только оперативный статус изменяем. Для квитанций — публикация без замены."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + uuid4().hex + ".tmp")
    write_new(temp, canonical(data) + b"\n")
    for attempt in range(6):
        try:
            if mutable:
                temp.replace(path)
            elif os.name == "nt":
                temp.rename(path)  # Windows не замещает существующий файл.
            else:
                os.link(temp, path)
                temp.unlink()  # Только собственное временное имя после успешной публикации.
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.1)


def _receipt(path, record):
    stamp = {"record_sha256": record["record_sha256"]}
    if path.exists():
        require(read_json(path) == stamp, f"Конфликт квитанции {path}")
    else:
        atomic_json(path, stamp)


def _pending(target):
    return target.with_name("." + target.name + ".pending")


def _commit(directory, target, receipt, record):
    require(not target.exists() and not receipt.exists(), f"Запись уже существует: {target}")
    # Публикуем оба файла одновременно на том же томе. Участники держат один lock.
    directory.rename(target)
    _receipt(receipt, record)


def pack_training(m, run, runtime, result):
    state = result["state_bytes"]
    require(isinstance(state, bytes) and state, "Пустой checkpoint")
    metadata = signed(dict(
        configuration=immutable_settings(m, run), runtime=runtime,
        state_file_sha256=sha(state), train_seconds=result["train_seconds"],
        **{k: result[k] for k in STATE_HASHES[1:]},
    ))
    return {"state.brian2": state, "metadata.json": canonical(metadata) + b"\n"}


def pack_evaluation(run, condition, metadata, result):
    context = result_context(run, condition, metadata, result["input_sha256"],
                             result["noise_field_sha256"])
    images = canonical(dict(key=context["key"], context_sha256=digest(context),
                            per_image=result["per_image"])) + b"\n"
    record = signed(dict(context=context, context_sha256=digest(context),
                         images_file_sha256=sha(images), metrics=result["metrics"]))
    return {"images.json": images, "result.json": canonical(record) + b"\n"}


def publish(root, m, run, runtime, fields, result, condition=None, metadata=None):
    """Вызывается только в родительском процессе. Валидация до видимости каталога."""
    target, receipt = bundle_paths(root, run, condition)
    pending = _pending(target)
    require(not target.exists() and not receipt.exists(), f"Запись уже существует: {target}")
    if condition is None:
        files = pack_training(m, run, runtime, result)
    else:
        files = pack_evaluation(run, condition, metadata, result)
    pending.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        write_new(pending / name, content)
    record = verify_bundle(pending, m, run, condition, metadata, runtime=runtime,
                           truth=test_labels(root, m, run) if condition else None)
    if condition is not None:
        check_fields(fields, run, condition, record["context"]["noise_field_sha256"])
    _commit(pending, target, receipt, record)
    return record


def recover(root, m, runtime, log, *, fields=None):
    """После сбоя распознать записанные файлы до выдачи задач. Не удалять остатки."""
    fields = {} if fields is None else dict(fields)
    for run in m["runs"][1:]:
        metadata = None
        truth = test_labels(root, m, run)
        for condition in [None, *m["conditions_per_run"]]:
            target, receipt = bundle_paths(root, run, condition)
            pending = _pending(target)
            if not (target.exists() or pending.exists() or receipt.exists()):
                continue
            require(condition is None or metadata is not None, f"Тест без состояния: {target}")
            require(not (target.exists() and pending.exists()), f"Конфликт публикации {target}")
            if not target.exists():
                require(not receipt.exists(), f"Утрачен зарегистрированный комплект {target}")
                # Последний файл записывается только после полного первого файла.
                last = pending / ("result.json" if condition else "metadata.json")
                try:
                    read_json(last)
                except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
                    quarantine = pending.with_name(".incomplete-" + uuid4().hex)
                    pending.rename(quarantine)
                    log("incomplete", path=str(quarantine), target=target.name)
                    continue
            directory = target if target.exists() else pending
            record = verify_bundle(directory, m, run, condition, metadata, runtime=runtime,
                                   truth=truth)
            if condition:
                check_fields(fields, run, condition, record["context"]["noise_field_sha256"])
            else:
                metadata = record
            if directory == pending:
                _commit(pending, target, receipt, record)
                log("recovered", path=str(target))
            elif not receipt.exists():
                _receipt(receipt, record)
                log("receipt_recovered", path=str(target))
            else:
                _receipt(receipt, record)
