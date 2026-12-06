"""Preregister development runs and estimate operational electricity from elapsed time."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path


RUN_DIR = Path(__file__).resolve().parent / "results" / "runs"
STAGES = ("development", "final_training", "evaluation", "part_c", "artefacts")
LEVELS = ("low", "central", "high")
METHOD = "CrisisMMD coursework engineering estimate v1.0"


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@lru_cache(maxsize=1)
def hardware():
    cpu = platform.processor() or platform.machine()
    gpu = None
    ram_gib = None
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        display_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, display_key) as base:
                for index in range(winreg.QueryInfoKey(base)[0]):
                    name = winreg.EnumKey(base, index)
                    if name.isdigit():
                        with winreg.OpenKey(base, name) as key:
                            candidate = winreg.QueryValueEx(key, "DriverDesc")[0]
                            if "NVIDIA" in candidate.upper():
                                gpu = candidate
                                break
        except OSError:
            pass
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (name, ctypes.c_uint64) for name in
                ("physical", "available", "page", "available_page", "virtual", "available_virtual", "extended")
            ]

        memory = MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            ram_gib = round(memory.physical / 2**30, 1)
    elif sys.platform.startswith("linux"):
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_gib = round(int(line.split()[1]) / 2**20, 1)
                break
        for path in Path("/proc/driver/nvidia/gpus").glob("*/information"):
            for line in path.read_text().splitlines():
                if line.startswith("Model:"):
                    gpu = line.split(":", 1)[1].strip()
                    break
            if gpu:
                break
    return {"cpu_model": cpu, "gpu_model": gpu, "host_logical_cpus": os.cpu_count(),
            "host_ram_gib": ram_gib, "os": platform.system(), "device_count": 1}


def power_scenarios(device):
    """Illustrative active-power/PUE envelopes, with all factors written to each log."""
    gpu_active = device.lower().startswith(("gpu", "cuda", "mps", "rocm"))
    # The original workstation has a 170 W CPU design envelope and a 360 W GPU limit.
    # Other machines can supply their reference powers explicitly.
    cpu_w = float(os.environ.get("CRISIS_CPU_W", 170))
    gpu_w = float(os.environ.get("CRISIS_GPU_W", 360)) if gpu_active else 0.0
    cpu_util = (0.06, 0.18, 0.45) if gpu_active else (0.08, 0.28, 0.70)
    out = {}
    for index, level in enumerate(LEVELS):
        cpu_u = cpu_util[index]
        gpu_u = (0.05, 0.30, 0.75)[index] if gpu_active else 0.0
        memory_w = (4, 8, 16)[index]
        pue = (1, 1.10, 1.25)[index]
        intensity = (100, 200, 400)[index]
        out[level] = {"cpu_reference_w": cpu_w, "cpu_fraction": cpu_u,
                      "gpu_reference_w": gpu_w, "gpu_fraction": gpu_u,
                      "ram_w": memory_w, "pue": pue, "intensity_g_per_kwh": intensity,
                      "effective_w": (cpu_w * cpu_u + gpu_w * gpu_u + memory_w) * pue}
    return out


def calculate_impact(record, seconds):
    record["runtime_seconds"] = seconds
    for level, values in record["power_scenarios"].items():
        energy = seconds / 3600 * values["effective_w"] / 1000
        record[f"energy_{level}_kwh"] = energy
        record[f"emissions_{level}_kg"] = energy * values["intensity_g_per_kwh"] / 1000


class Run:
    """Use one context per sequential job; .update() persists incremental progress."""

    def __init__(self, experiment_id, *, part, task, model, seed, stage, purpose,
                 device="cpu", run_type="final", n_train=0, fraction=1.0,
                 batch_size=None, cache=None, rerun_reason=None, activity=None,
                 reported=True, run_dir=RUN_DIR, **metadata):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", experiment_id) or experiment_id in {".", ".."}:
            raise ValueError(f"Invalid experiment ID {experiment_id!r}")
        if stage not in STAGES or run_type not in {"debug", "exploratory", "final"}:
            raise ValueError(f"Unknown stage or planned run type: {stage}, {run_type}")
        if n_train < 0 or not 0 <= fraction <= 1:
            raise ValueError("n_train must be nonnegative and fraction must be in [0,1]")
        device = str(device)
        self.path = Path(run_dir) / f"{experiment_id}.json"
        self.power = power_scenarios(device)
        self.started = None
        self.record = dict(metadata)
        self.record.update({
            "experiment_id": experiment_id, "part": part, "task": task, "model": model,
            "seed": seed, "stage": stage, "purpose": purpose, "device": device,
            "planned_type": run_type, "run_type": run_type, "n_train": n_train,
            "fraction": fraction, "batch_size": batch_size, "cache": cache,
            "rerun_reason": rerun_reason, "reported": reported,
            "activity": activity or {"evaluation": "evaluation", "artefacts": "artefact"}.get(stage, "training"),
            "epochs": 0, "examples_processed": 0, "val_f1": None, "test_f1": None,
            "fixed_seconds": 0.0, "status": "registered", "registered_utc": utc_now(),
            "hardware": hardware(), "method": METHOD,
            "region_scenario": "Illustrative UK electricity supply, not a verified location or hourly factor",
            "intensity_source": "Assumed UK scenario: central 200, sensitivity 100–400 gCO2e/kWh",
            "power_scenarios": self.power,
        })

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("x", encoding="utf-8") as handle:
            json.dump(self.record, handle, ensure_ascii=False, indent=2, allow_nan=False)
        self.record.update(status="running", started_utc=utc_now())
        self.started = time.perf_counter()
        self.update()
        return self

    def update(self, **fields):
        if self.started is None:
            raise RuntimeError("Update a run inside its context")
        self.record.update(fields)
        calculate_impact(self.record, time.perf_counter() - self.started)
        self.record["updated_utc"] = utc_now()
        temp = self.path.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(self.record, indent=2, ensure_ascii=False, allow_nan=False),
                            encoding="utf-8")
            os.replace(temp, self.path)
        finally:
            temp.unlink(missing_ok=True)

    @contextmanager
    def fixed(self):
        """Optionally time a data-independent phase for the scaling analysis."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record["fixed_seconds"] += time.perf_counter() - start

    def __exit__(self, exc_type, exc, traceback):
        if exc_type:
            status = "interrupted" if issubclass(exc_type, (KeyboardInterrupt, SystemExit)) else "failed"
            self.record.update(run_type="failed", exception=f"{exc_type.__name__}: {exc}")
        else:
            status = self.record["status"]
            if status in {"registered", "running"}:
                status = "completed"
        self.update(status=status, ended_utc=utc_now())
        self.started = None
        return False
