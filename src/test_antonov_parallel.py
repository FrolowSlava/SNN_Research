"""Синтетические проверки, только stdlib. Состояния и метрики создаются в TEMP."""
import io
import json
import multiprocessing as mp
import os
import signal
import sys
import unittest
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from snn_parallel import contracts as checks
from snn_parallel import coordinator as driver
from snn_parallel import storage
from snn_parallel.analysis import summarize

FAKE_RUNTIME = {"code_sha256": checks.sha(b"TEST ONLY")}
TRUTH = [2, 1, 0] * 100


def _check_lock(directory):
    try:
        with storage.series_lock(directory):
            return True
    except RuntimeError:
        return False


def _training():
    return dict(state_bytes=b"TEST ONLY", train_seconds=1.0,
                **{k: checks.sha(k.encode()) for k in checks.STATE_HASHES[1:]})


def _answers(run_id, cid):
    # Нулевой ответ и равный ненулевой максимум всегда выбирают первую группу.
    repeat = int(cid.split("-r")[-1])
    images = [dict(position=i, test_index=i, true_digit=y, predicted_digit=2, tie=True,
                   silence=i < 150, group_spike_counts=([0, 0, 0] if i < 150 else [4, 4, 1]))
              for i, y in enumerate(TRUTH)]
    return dict(input_sha256=checks.digest([run_id, cid]),
                noise_field_sha256=checks.digest([run_id, repeat]) if repeat else None,
                metrics=dict(cm=[[100, 0, 0]] * 3, correct_by_class=[100, 0, 0],
                             correct=100, incorrect=200, accuracy=100/300,
                             ties_pct=100, silence_pct=50, test_seconds=2.0),
                per_image=images)


def _fake_worker(root, job, runtime, expected):
    if (job.run_id not in range(2, 6) or runtime != FAKE_RUNTIME
            or os.environ.get("OPENBLAS_NUM_THREADS") != "1"
            or mp.get_start_method() != "spawn" or "brian2" in sys.modules):
        raise AssertionError("Нарушена изоляция теста")
    if job.condition_id is None:
        return _training()
    directory = root / "checkpoints" / f"synthetic-{job.run_id}"
    marker = checks.read_json(directory / "receipts/checkpoint.json")
    if marker["record_sha256"] != expected:
        raise AssertionError("Тест выдан до фиксации checkpoint")
    return _answers(job.run_id, job.condition_id)


def _fail_once(root, job, runtime, expected):
    if job.run_id == 2 and job.condition_id and "gaussian" in job.condition_id:
        raise ValueError("synthetic stop")
    return _fake_worker(root, job, runtime, expected)


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="snn-mock-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        m = self.m = checks.load_manifest(Path(__file__).resolve().parents[1])
        m["series_id"] = "synthetic-only"
        for run in m["runs"]:
            rid = run["run_id"]
            run.update(run_key=f"synthetic-only/{rid}", run_label=f"synthetic-{rid}",
                       planned_output_root=f"checkpoints/synthetic-{rid}",
                       classes=[2, 1, 0], test_indices=list(range(300)))
            run["condition_keys"] = [checks.condition_key(run, c) for c in m["conditions_per_run"]]
        self.run2 = m["runs"][1]
        self.clean = m["conditions_per_run"][0]
        self.directory = self.root / "checkpoints" / m["series_id"]
        # В искусственных файлах нет данных MNIST, настоящих метрик и состояния Brian2.
        self.enterContext(patch.dict(os.environ))
        self.enterContext(patch.object(driver, "load_manifest", return_value=m))
        self.enterContext(patch.object(driver, "verify_sources"))
        self.enterContext(patch.object(driver, "runtime_info", return_value=FAKE_RUNTIME))
        self.enterContext(patch.object(checks, "_reference", return_value=self._fake_first()))
        for module in (checks, storage):
            self.enterContext(patch.object(module, "test_labels", return_value=TRUTH))
        self.enterContext(redirect_stdout(io.StringIO()))

    def _fake_first(self):
        rows = {}
        run = self.m["runs"][0]
        for c in self.m["conditions_per_run"]:
            metrics = dict(cm=[[100, 0, 0], [0, 100, 0], [0, 0, 100]],
                           correct_by_class=[100] * 3, correct=300, incorrect=0,
                           accuracy=1, ties_pct=0, silence_pct=0, test_seconds=1)
            rows[checks.condition_key(run, c)] = checks._row(run, c, metrics, 1)
        return rows

    def _execute(self, workers, worker):
        return driver.execute(self.root, self.m["series_id"], workers, worker=worker)

    def _publish(self):
        return storage.publish(self.root, self.m, self.run2, FAKE_RUNTIME, {}, _training())

    def test_spawn_lock(self):
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
            with storage.series_lock(self.directory):
                self.assertFalse(pool.submit(_check_lock, self.directory).result(timeout=30))
            self.assertTrue(pool.submit(_check_lock, self.directory).result(timeout=30))

    def test_failure_resume_and_statistics(self):
        plan = driver.dry_run(self.root)
        self.assertEqual((plan["pending_trainings"], plan["pending_passes"]), (4, 100))
        self.assertFalse(self.directory.exists())
        with self.assertRaisesRegex(RuntimeError, "synthetic stop"):
            self._execute(1, _fail_once)
        status = checks.read_json(self.directory / "status.json")
        self.assertEqual(status["phase"], "failed")
        self.assertIn("job_error", (self.directory / status["log"]).read_text(encoding="utf-8"))
        paused = driver.dry_run(self.root)
        self.assertEqual((paused["pending_trainings"], paused["pending_passes"]), (0, 99))
        first = checks.bundle_paths(self.root, self.run2, self.clean)[0] / "result.json"
        stamp = (first.stat().st_mtime_ns, first.read_bytes())
        resumed = self._execute(2, _fake_worker)
        self.assertEqual(resumed["phase"], "complete")
        self.assertEqual((resumed["session_trainings"], resumed["session_passes"]), (0, 99))
        self.assertEqual((first.stat().st_mtime_ns, first.read_bytes()), stamp)
        published = [json.loads(line)["job"] for path in self.directory.glob("events-*.jsonl")
                     for line in path.read_text(encoding="utf-8").splitlines()
                     if json.loads(line)["event"] == "published"]
        self.assertEqual(len(published), 104)
        self.assertEqual(len({(v["run_id"], v["condition_id"]) for v in published}), 104)
        with patch.object(driver, "ProcessPoolExecutor", side_effect=AssertionError):
            again = self._execute(1, _fake_worker)
            self.assertEqual(again["session_passes"], 0)
        rows = checks.scan_results(self.root, self.m)
        report = summarize(self.m, rows)
        self.assertTrue(report["complete"])
        self.assertEqual(report["between_runs"][0]["accuracy_pct"]["n"], 5)
        self.assertAlmostEqual(report["without_first"][0]["accuracy_pct"]["mean"], 100/3)
        self.assertAlmostEqual(report["all_minus_without_first"][0]["accuracy_pp"], 40/3)
        self.assertIsNone(report["runs"][0]["points"][0]["accuracy_pct"]["sd"])
        rows.pop(self.run2["condition_keys"][1])
        incomplete = summarize(self.m, rows)
        self.assertIsNone(incomplete["between_runs"])
        self.assertIsNone(incomplete["without_first"])
        self.assertEqual(len(incomplete["runs"][1]["points"]), 8)
        self.assertNotIn("brian2", sys.modules)

    def test_pending_and_receipt_recovery(self):
        target, receipt = checks.bundle_paths(self.root, self.run2)
        with patch.object(storage, "_commit", side_effect=OSError("stop")):
            with self.assertRaises(OSError):
                self._publish()
        self.assertFalse(target.exists())
        with self.assertRaises(ValueError):
            driver.dry_run(self.root)
        storage.recover(self.root, self.m, FAKE_RUNTIME, lambda *a, **k: None)
        self.assertTrue(receipt.exists())
        meta = checks.read_json(target / "metadata.json")
        with patch.object(storage, "_receipt", side_effect=OSError("stop")):
            with self.assertRaises(OSError):
                storage.publish(self.root, self.m, self.run2, FAKE_RUNTIME, {},
                                _answers(2, self.clean["condition_id"]), self.clean, meta)
        _, marker = checks.bundle_paths(self.root, self.run2, self.clean)
        self.assertFalse(marker.exists())
        storage.recover(self.root, self.m, FAKE_RUNTIME, lambda *a, **k: None)
        self.assertTrue(marker.exists())
        self.assertEqual(driver.dry_run(self.root)["pending_passes"], 99)

    def test_ctrl_c_drains_only_dispatched_jobs(self):
        def request_stop(path, data, **options):
            storage.atomic_json(path, data, **options)
            if data["phase"] == "running":
                signal.getsignal(signal.SIGINT)(signal.SIGINT, None)

        with patch.object(driver, "atomic_json", side_effect=request_stop):
            state = self._execute(2, _fake_worker)
        self.assertEqual(state["phase"], "interrupted")
        self.assertEqual((state["session_trainings"], state["session_passes"]), (2, 0))
        self.assertEqual(driver.dry_run(self.root)["pending_training_ids"], [4, 5])

    def test_status_failure_keeps_dispatched_jobs(self):
        def busy(path, data, **options):
            if data["phase"] == "running":
                raise PermissionError("synthetic busy")
            storage.atomic_json(path, data, **options)

        with patch.object(driver, "atomic_json", side_effect=busy):
            with self.assertRaisesRegex(RuntimeError, "synthetic busy"):
                self._execute(2, _fake_worker)
        self.assertEqual(driver.dry_run(self.root)["pending_training_ids"], [4, 5])

    def test_no_overwrite_corruption_or_missing_state(self):
        self._publish()
        target, _ = checks.bundle_paths(self.root, self.run2)
        with self.assertRaises(ValueError):
            self._publish()
        with self.assertRaises(ValueError):
            checks.bundle_paths(self.root, self.m["runs"][0])
        (target / "state.brian2").write_bytes(b"corrupt synthetic state")
        self.assertEqual(len(checks.scan_results(self.root, self.m)), 25)
        with self.assertRaises(ValueError):
            driver.dry_run(self.root)
        target.rename(target.with_name(".saved-synthetic"))
        with self.assertRaises(ValueError):
            storage.recover(self.root, self.m, FAKE_RUNTIME, lambda *a, **k: None)

    def test_bad_image_or_field(self):
        meta = self._publish()
        result = _answers(2, self.clean["condition_id"])
        result["per_image"][1]["predicted_digit"] = 1
        with self.assertRaises(ValueError):
            storage.publish(self.root, self.m, self.run2, FAKE_RUNTIME, {}, result, self.clean, meta)
        self.assertFalse(checks.bundle_paths(self.root, self.run2, self.clean)[0].exists())
        c = self.m["conditions_per_run"][1]
        with self.assertRaises(ValueError):
            checks.check_fields({(2, 1): "A"}, self.run2, c, "B")

    def test_truncated_staging_never_published(self):
        target, _ = checks.bundle_paths(self.root, self.run2)
        pending = target.with_name(".checkpoint.pending")
        pending.mkdir(parents=True)
        (pending / "metadata.json").write_bytes(b"{")
        storage.recover(self.root, self.m, FAKE_RUNTIME, lambda *a, **k: None)
        self.assertFalse(target.exists())
        self.assertEqual(len(list(target.parent.glob(".incomplete-*"))), 1)
        self.assertEqual(driver.dry_run(self.root)["pending_trainings"], 4)


if __name__ == "__main__":
    mp.freeze_support()
    unittest.main()
