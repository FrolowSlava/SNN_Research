"""Мониторинг дерева координатора SVHN. Импорт не запускает сбор данных."""

import os
from threading import Event, Thread
from time import monotonic

from snn_parallel.local_monitor import ThermalZone
from snn_parallel.resources import ResourceMonitor


def _mib(value):
    return round(value / 2**20, 2) if value is not None else None


class Telemetry:
    """CPU дерева указан в процентах полной мощности машины.

    Пик RSS — максимум наблюдений суммы резидентной памяти. Общие страницы
    могут учитываться повторно. THM0 — зона ACPI, температура ядер неизвестна.
    """

    def __init__(self, interval=0.5):
        if interval < 0.25:
            raise ValueError("Интервал измерения CPU должен быть не меньше 0,25 с")
        self.interval = interval
        self.samples = []
        self._stop = Event()
        self._thermal = ThermalZone()
        self._readings = {}
        self._elapsed = None

    def __enter__(self):
        self._start = monotonic()
        self._thread = Thread(target=self._collect, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._elapsed = monotonic() - self._start
        self._stop.set()
        self._thread.join()

    def _collect(self):
        # Один и тот же поток инициализирует и опрашивает счётчик psutil.
        monitor = ResourceMonitor()
        while True:
            row = monitor.sample()
            zone = dict(self._thermal.sample())
            if os.name != "nt":
                zone["status"] = "unavailable"
            if zone["status"] == "ok":
                self._readings[zone["utc"]] = zone["celsius"]
            row.update(temperature=zone, available_mib=None)
            if monitor.ps is not None:
                try:
                    row["available_mib"] = _mib(monitor.ps.virtual_memory().available)
                except (OSError, monitor.ps.Error, NotImplementedError):
                    pass
            self.samples.append(row)
            if self._stop.is_set():
                break
            self._stop.wait(self.interval)

    def latest(self):
        row = self.samples[-1] if self.samples else {}
        zone = {"zone": "THM0", "utc": None, "status": "pending", "celsius": None}
        zone.update(row.get("temperature", {}))
        readings = self._readings.copy()
        zone.update(peak_celsius=max(readings.values(), default=None), readings=len(readings),
                    cpu_celsius=None, cpu_status="unavailable")
        elapsed = monotonic() - self._start if self._elapsed is None else self._elapsed
        return dict(elapsed_s=round(elapsed, 4), rss_mib=_mib(row.get("tree_rss_bytes")),
                    cpu_pct=row.get("tree_cpu_normalized_pct"),
                    system_cpu_pct=row.get("system_cpu_pct"),
                    available_mib=row.get("available_mib"), temperature=zone,
                    partial=row.get("partial", True))

    def summary(self):
        samples = self.samples.copy()
        values = self.latest()

        def weighted(key):
            pairs = [(r[key], r["cpu_interval_seconds"]) for r in samples
                     if r[key] is not None and r["cpu_interval_seconds"]]
            seconds = sum(t for _, t in pairs)
            return round(sum(v*t for v, t in pairs) / seconds, 3) if seconds else None

        def valid(key):
            return (r[key] for r in samples if r[key] is not None)

        return dict(
            elapsed_s=values["elapsed_s"], samples_count=len(samples),
            partial_count=sum(r["partial"] for r in samples),
            peak_rss_mib=_mib(max(valid("peak_sampled_tree_rss_bytes"), default=None)),
            min_available_mib=min(valid("available_mib"), default=None),
            mean_cpu_pct=weighted("tree_cpu_normalized_pct"),
            peak_cpu_pct=max(valid("tree_cpu_normalized_pct"), default=None),
            mean_system_cpu_pct=weighted("system_cpu_pct"),
            temperature=values["temperature"],
        )
