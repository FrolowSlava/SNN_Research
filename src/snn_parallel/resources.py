"""Ограничения потоков и необязательная телеметрия локального запуска."""

import os
import time


def limit_threads() -> None:
    """Вызывать в CLI до создания пула и импорта численных библиотек."""
    for name in (
        "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS",
    ):
        os.environ[name] = "1"


class ResourceMonitor:
    """Снимки координатора и его потомков. 100% CPU — один логический процессор.

    Сумма RSS может повторно учитывать общие страницы. Пик относится только
    к моментам опроса. При смене процессов CPU учитывает только процессы,
    присутствующие на обеих границах интервала, и помечается как неполный.
    """

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.logical = os.cpu_count()
        self.peak = None
        self.previous = {}
        self.last = None
        try:
            import psutil
        except (ImportError, OSError):
            self.ps = None
        else:
            self.ps = psutil
            self.sample()  # Начальная точка для обоих счётчиков CPU.

    def sample(self) -> dict:
        now = time.monotonic()
        result = dict(
            elapsed_seconds=round(now - self.started, 3),
            logical_cpus=self.logical,
            cpu_interval_seconds=None,
            tree_cpu_pct=None,
            tree_cpu_normalized_pct=None,
            system_cpu_pct=None,
            tree_rss_bytes=None,
            peak_sampled_tree_rss_bytes=self.peak,
            sampled_processes=0,
            partial=True,
        )
        ps = self.ps
        if ps is None:
            return result
        try:
            parent = ps.Process()
            processes = [parent, *parent.children(recursive=True)]
            current = {}
            rss = 0
            for proc in processes:
                try:
                    with proc.oneshot():
                        key = (proc.pid, proc.create_time())
                        cpu = proc.cpu_times()
                        rss += proc.memory_info().rss
                        current[key] = cpu.user + cpu.system
                except (ps.Error, OSError):
                    continue
            if not current:
                return result
            self.peak = max(self.peak or 0, rss)
            result.update(tree_rss_bytes=rss, peak_sampled_tree_rss_bytes=self.peak,
                          sampled_processes=len(current))
            # Не делим небольшие кванты системного времени на микросекунды
            # между сообщениями о почти одновременном завершении двух задач.
            if self.last is not None and now - self.last < 0.25:
                return result
            system = ps.cpu_percent(interval=None)
            shared = current.keys() & self.previous.keys()
            if self.last is not None and shared:
                interval = now - self.last
                delta = sum(max(0, current[k] - self.previous[k]) for k in shared)
                pct = 100 * delta / interval
                result.update(
                    cpu_interval_seconds=round(interval, 3),
                    tree_cpu_pct=round(pct, 2),
                    tree_cpu_normalized_pct=round(pct / self.logical, 2) if self.logical else None,
                    system_cpu_pct=system,
                    partial=len(current) != len(processes) or current.keys() != self.previous.keys(),
                )
            self.previous, self.last = current, now
        except (ps.Error, OSError, NotImplementedError):
            self.previous, self.last = {}, None
        return result
