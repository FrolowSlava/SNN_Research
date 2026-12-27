"""Operational monitoring for an unattended Windows coordinator. No model imports."""
import os
import subprocess
import threading
import time
from datetime import datetime, timezone


class ThermalZone:
    """Windows thermal zone THM0. Do not interpret it as CPU package temperature."""

    def __init__(self):
        self.last = {"zone": "THM0", "celsius": None, "status": "pending"}
        self.next_read = 0.0
        self.reader = None

    def _read(self):
        command = (
            "$ErrorActionPreference='Stop'; "
            "$item=Get-CimInstance -ClassName Win32_PerfFormattedData_Counters_ThermalZoneInformation "
            "-OperationTimeoutSec 8 | Where-Object { $_.Name -like '*THM0' } | Select-Object -First 1; "
            "if ($item.HighPrecisionTemperature -gt 0) { [int]$item.HighPrecisionTemperature }"
        )
        result = {"zone": "THM0", "celsius": None, "status": "unavailable"}
        try:
            output = subprocess.check_output(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                timeout=12, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
            )
            temperature = int(output.strip()) / 10 - 273.15
            if -50 < temperature < 160:
                result.update(celsius=round(temperature, 2), status="ok")
        except (ValueError, OSError, subprocess.SubprocessError):
            pass
        result["utc"] = datetime.now(timezone.utc).isoformat()
        self.last = result

    def sample(self):
        now = time.monotonic()
        if os.name == "nt" and now >= self.next_read and not (self.reader and self.reader.is_alive()):
            self.next_read = now + 60
            self.reader = threading.Thread(target=self._read, daemon=True)
            self.reader.start()
        return self.last
