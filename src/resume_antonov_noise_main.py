"""Локальное продолжение утверждённой серии с сохранённого состояния Brian2."""

import json
import sys
import linecache
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from traceback import format_exc

for output in (sys.stdout, sys.stderr):
    if hasattr(output, "reconfigure"):
        output.reconfigure(encoding="utf-8")
os.environ["PYTHONIOENCODING"] = "utf-8"

repo = Path(__file__).resolve().parents[1]
os.chdir(repo)
notebook_path = repo / "notebooks/Antonov_Model_STDP-ALL_LTD_MNIST_Noise.ipynb"
checkpoint_root = repo / "checkpoints/antonov-noise-main"
status_path = checkpoint_root / "run-status.json"
nb = json.loads(notebook_path.read_bytes())
ns = {"__name__": "__main__"}
expected = {
    "run_label": "antonov-noise-main",
    "protocol": "control",
    "class_policy": "random",
    "classes": None,
    "train_per_class": 40,
    "test_per_class": 100,
    "n_runs": 1,
    "noise_repeats": 3,
    "base_seed": 2026,
    "noise_space": "svhn_centered",
    "sigmas": [0.0, 0.05, 0.10, 0.20, 0.30],
}

# До обновления индикатора убеждаемся, что предыдущий исполнитель завершился.
if os.name == "nt" and status_path.exists():
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]

    previous = json.loads(status_path.read_bytes())
    previous_pid = previous.get("pid")
    if previous.get("state") in {"starting", "running"} and previous_pid != os.getpid():
        handle = kernel.OpenProcess(0x00100000, False, previous_pid)
        if handle:
            try:
                if kernel.WaitForSingleObject(handle, 0) == 0x102:
                    raise RuntimeError(f"Исполнитель {previous_pid} ещё работает.")
            finally:
                kernel.CloseHandle(handle)

    if not any(checkpoint_root.glob("trained-*/state.brian2")):
        raise FileNotFoundError("Для продолжения нужен сохранённый обученный checkpoint.")
else:
    previous = {}

started = time.perf_counter()
adopted = datetime.now(timezone.utc)
start_utc = previous.get("start_utc") or adopted.isoformat()
earlier_elapsed = max(0.0, (adopted - datetime.fromisoformat(start_utc)).total_seconds())


def publish(state, **info):
    status = {
        "state": state,
        "pid": os.getpid(),
        "start_utc": start_utc,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": earlier_elapsed + time.perf_counter() - started,
        **info,
    }
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=checkpoint_root, suffix=".tmp", delete=False) as handle:
        handle.write(json.dumps(status, ensure_ascii=False, allow_nan=False, default=str) + "\n")
        staged = Path(handle.name)
    for attempt in range(5):
        try:
            staged.replace(status_path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.1)


def report_progress(event):
    publish("running", progress=event)


publish("starting", config=expected)
try:
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        filename = f"<antonov-main:{cell['id']}>"
        linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
        if cell["id"] == "run":
            if ns["SETTINGS"] != expected:
                raise RuntimeError(f"Конфигурация отличается от согласованной. {ns['SETTINGS']}")
            ns["RUN_MODE"] = "restore_only"
            ns["EXPERIMENT_PROGRESS"] = report_progress
        exec(compile(source, filename, "exec"), ns)
        if cell["id"] == "run":
            break
    rows = ns["results"]
    if len(rows) != 25 or any(row["run_id"] != 1 for row in rows):
        raise RuntimeError(f"Ожидалось 25 проходов одной сети. Получено {len(rows)}.")
    publish(
        "complete", completed_passes=len(rows), evaluated=sum(row["condition_source"] == "evaluated" for row in rows),
        restored=sum(row["condition_source"] == "resumed" for row in rows),
        train_seconds=rows[0]["train_seconds"], test_seconds=sum(row["test_seconds"] for row in rows),
        checkpoint=rows[0]["checkpoint"], conditions=[row["condition_file"] for row in rows],
    )
except BaseException:
    publish("failed", error=format_exc())
    raise
