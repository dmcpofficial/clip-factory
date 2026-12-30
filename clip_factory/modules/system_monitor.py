from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import threading
import time
from typing import Any


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


_LOCK = threading.Lock()
_PREV_CPU_TIMES: tuple[int, int, int] | None = None
_CACHE_TS: float = 0.0
_CACHE_DATA: dict[str, Any] = {
    "cpu_pct": 0.0,
    "ram": {"pct": 0.0, "used_gb": 0.0, "total_gb": 0.0},
    "gpu": {"available": False, "name": "", "pct": 0.0, "vram_used_gb": 0.0, "vram_total_gb": 0.0, "vram_pct": 0.0, "temp_c": None},
}
_SAMPLER_STARTED = False
_CACHE_TTL_SEC = 2.5


def _ft_to_int(ft: _FILETIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def _read_cpu_percent() -> float:
    """Fast stdlib CPU utilization % (Windows GetSystemTimes / Linux /proc/stat)."""
    global _PREV_CPU_TIMES
    if os.name == "nt":
        try:
            idle_ft, kernel_ft, user_ft = _FILETIME(), _FILETIME(), _FILETIME()
            if ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle_ft), ctypes.byref(kernel_ft), ctypes.byref(user_ft)
            ):
                idle = _ft_to_int(idle_ft)
                kernel = _ft_to_int(kernel_ft)
                user = _ft_to_int(user_ft)
                prev = _PREV_CPU_TIMES
                _PREV_CPU_TIMES = (idle, kernel, user)
                if prev is not None:
                    d_idle = idle - prev[0]
                    d_total = (kernel - prev[1]) + (user - prev[2])
                    if d_total > 0:
                        busy = max(0.0, min(100.0, (1.0 - (d_idle / d_total)) * 100.0))
                        return round(busy, 1)
                return 0.0
        except Exception:
            pass
    else:
        try:
            with open("/proc/stat", "r", encoding="utf-8") as f:
                parts = [int(x) for x in f.readline().split()[1:8]]
            idle = parts[3] + parts[4]
            total = sum(parts)
            prev = _PREV_CPU_TIMES
            _PREV_CPU_TIMES = (idle, total, 0)
            if prev is not None:
                d_idle = idle - prev[0]
                d_total = total - prev[1]
                if d_total > 0:
                    return round(max(0.0, min(100.0, (1.0 - (d_idle / d_total)) * 100.0)), 1)
        except Exception:
            pass
    return 0.0


def _read_ram_stats() -> dict[str, Any]:
    """Fast stdlib physical RAM stats (Windows GlobalMemoryStatusEx / Linux /proc/meminfo)."""
    if os.name == "nt":
        try:
            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                total_gb = st.ullTotalPhys / (1024 ** 3)
                used_gb = (st.ullTotalPhys - st.ullAvailPhys) / (1024 ** 3)
                pct = (used_gb / total_gb * 100.0) if total_gb > 0 else float(st.dwMemoryLoad)
                return {
                    "pct": round(max(0.0, min(100.0, pct)), 1),
                    "used_gb": round(used_gb, 1),
                    "total_gb": round(total_gb, 1),
                }
        except Exception:
            pass
    else:
        try:
            info: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        info[k.strip()] = int(v.strip().split()[0]) * 1024
            total = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", info.get("MemFree", 0))
            if total > 0:
                used = max(0, total - avail)
                return {
                    "pct": round(used / total * 100.0, 1),
                    "used_gb": round(used / (1024 ** 3), 1),
                    "total_gb": round(total / (1024 ** 3), 1),
                }
        except Exception:
            pass
    return {"pct": 0.0, "used_gb": 0.0, "total_gb": 0.0}


def _read_gpu_stats() -> dict[str, Any]:
    """Query NVIDIA GPU utilization, VRAM, and temperature via nvidia-smi (no window flash)."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False, "name": "", "pct": 0.0, "vram_used_gb": 0.0, "vram_total_gb": 0.0, "vram_pct": 0.0, "temp_c": None}
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 2.0,
            "check": False,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        res = subprocess.run(
            [
                smi,
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            **kwargs,
        )
        if res.returncode == 0 and res.stdout.strip():
            line = res.stdout.strip().splitlines()[0]
            cols = [c.strip() for c in line.split(",")]
            if len(cols) >= 5:
                name = cols[0]
                util = float(cols[1]) if cols[1].replace(".", "", 1).isdigit() else 0.0
                mem_used_mb = float(cols[2]) if cols[2].replace(".", "", 1).isdigit() else 0.0
                mem_total_mb = float(cols[3]) if cols[3].replace(".", "", 1).isdigit() else 0.0
                temp_c = int(float(cols[4])) if cols[4].replace(".", "", 1).isdigit() else None
                vram_pct = (mem_used_mb / mem_total_mb * 100.0) if mem_total_mb > 0 else 0.0
                return {
                    "available": True,
                    "name": name,
                    "pct": round(max(0.0, min(100.0, util)), 1),
                    "vram_used_gb": round(mem_used_mb / 1024.0, 1),
                    "vram_total_gb": round(mem_total_mb / 1024.0, 1),
                    "vram_pct": round(max(0.0, min(100.0, vram_pct)), 1),
                    "temp_c": temp_c,
                }
    except Exception:
        pass
    return {"available": False, "name": "", "pct": 0.0, "vram_used_gb": 0.0, "vram_total_gb": 0.0, "vram_pct": 0.0, "temp_c": None}


_NET_PREV = {"t": 0.0, "rx": 0, "tx": 0}


def _read_net_totals() -> tuple[int, int]:
    """Total bytes received/sent across non-loopback interfaces (Windows GetIfTable)."""
    try:
        import ctypes
        from ctypes import wintypes
        size = wintypes.ULONG(0)
        ctypes.windll.iphlpapi.GetIfTable(None, ctypes.byref(size), False)
        buf = ctypes.create_string_buffer(size.value)
        if ctypes.windll.iphlpapi.GetIfTable(buf, ctypes.byref(size), False) != 0:
            return 0, 0
        n = int.from_bytes(buf.raw[0:4], "little")
        rx = tx = 0
        row = 860
        for i in range(n):
            b = buf.raw[4 + i * row: 4 + (i + 1) * row]
            itype = int.from_bytes(b[516:520], "little")
            if itype == 24:  # loopback
                continue
            rx += int.from_bytes(b[552:556], "little")
            tx += int.from_bytes(b[576:580], "little")
        return rx, tx
    except Exception:
        return 0, 0


def _read_net_speed() -> dict[str, float]:
    now = time.monotonic()
    rx, tx = _read_net_totals()
    p = _NET_PREV
    down = up = 0.0
    if p["t"] and now > p["t"] and rx >= p["rx"] and tx >= p["tx"]:
        dt = now - p["t"]
        down = (rx - p["rx"]) / dt
        up = (tx - p["tx"]) / dt
    p.update(t=now, rx=rx, tx=tx)
    return {"down_bps": round(down), "up_bps": round(up)}


def _sample_once() -> dict[str, Any]:
    global _CACHE_TS, _CACHE_DATA
    cpu_pct = _read_cpu_percent()
    ram = _read_ram_stats()
    gpu = _read_gpu_stats()
    data = {"cpu_pct": cpu_pct, "ram": ram, "gpu": gpu, "net": _read_net_speed()}
    with _LOCK:
        _CACHE_TS = time.monotonic()
        _CACHE_DATA = data
    return data


def _bg_sampler_loop() -> None:
    while True:
        try:
            _sample_once()
        except Exception:
            pass
        time.sleep(_CACHE_TTL_SEC)


def _ensure_sampler_started() -> None:
    global _SAMPLER_STARTED
    if _SAMPLER_STARTED:
        return
    with _LOCK:
        if _SAMPLER_STARTED:
            return
        _SAMPLER_STARTED = True
        # Prime fast stdlib CPU+RAM immediately (0.1ms) without waiting on nvidia-smi
        _CACHE_DATA["cpu_pct"] = _read_cpu_percent()
        _CACHE_DATA["ram"] = _read_ram_stats()
        t = threading.Thread(target=_bg_sampler_loop, name="sys_telemetry", daemon=True)
        t.start()


def get_system_metrics(*, force: bool = False) -> dict[str, Any]:
    """Non-blocking O(1) read of cached CPU, GPU, and RAM stats refreshed by a background daemon thread."""
    if force:
        return _sample_once()
    _ensure_sampler_started()
    with _LOCK:
        return dict(_CACHE_DATA)
