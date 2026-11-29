"""Per-run operational energy accounting with explicit, editable assumptions.

Only computation inside ``with RunTracker(...):`` is in scope. Dataset downloads
and centrally prepared resources should happen outside that context. The default
is an engineering estimate, not a power measurement or a regional carbon claim.
No optional monitoring package is required to record a run.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import platform
import re
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


DEFAULT_CONFIG = {
    "cpu_power_w": 65.0,
    "cpu_utilization": 0.5,
    "ram_power_w": 5.0,
    "gpu_power_w": 0.0,
    "gpu_utilization": 0.0,
    "pue": 1.0,
    "energy_low_factor": 0.5,
    "energy_high_factor": 1.5,
    "carbon_intensity_g_per_kwh": None,
    "carbon_intensity_low_g_per_kwh": None,
    "carbon_intensity_high_g_per_kwh": None,
    "carbon_intensity_source": None,
    "assumption_source": "Generic CPU/RAM engineering scenario; replace with justified local assumptions.",
}

_METADATA_DEFAULTS = {
    "part": None,
    "task": None,
    "model": None,
    "seed": None,
    "run_type": "exploratory",
    "stage": "development",
    "purpose": None,
    "examples_processed": None,
    "dataset_fraction": None,
    "epochs_completed": 0,
    "batch_size": None,
    "device": "cpu",
    "device_count": 1,
    "validation_macro_f1": None,
    "test_macro_f1": None,
    "cache_used": False,
    "checkpoint_used": False,
    "reason_for_rerun": None,
    "interruption_reason": None,
}

_ALIASES = {
    "status": "run_status",
    "completed_epochs": "epochs_completed",
    "val_macro_f1": "validation_macro_f1",
    "val_f1": "validation_macro_f1",
    "train_examples": "examples_processed",
}
_RUN_TYPES = {"debug", "exploratory", "final", "failed"}
_TERMINAL_STATUSES = {"completed", "early-stopped", "failed", "interrupted"}
_RESERVED = {
    "experiment_id", "registered_at_utc", "started_at_utc", "ended_at_utc",
    "runtime_seconds", "energy_kwh", "energy_kwh_low", "energy_kwh_high",
    "emissions_kgco2e", "emissions_kgco2e_low", "emissions_kgco2e_high",
    "measurement_method", "measurement_status", "hardware", "assumptions",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_text(value: Any) -> str:
    # Reject non-finite numbers rather than quietly emitting invalid JSON.
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _canonical_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    return {_ALIASES.get(key, key): value for key, value in fields.items()}


def _hardware() -> dict[str, Any]:
    result = {
        "platform": platform.platform(),
        "processor": platform.processor() or None,
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "physical_cpu_count": None,
        "process_id": os.getpid(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "ram_bytes": None,
        "ram_source": "unavailable (optional psutil not installed)",
    }
    try:
        import psutil

        result["ram_bytes"] = int(psutil.virtual_memory().total)
        result["ram_source"] = "psutil.virtual_memory"
        result["physical_cpu_count"] = psutil.cpu_count(logical=False)
    except (ImportError, OSError, RuntimeError):
        pass
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                result["processor"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except (ImportError, OSError):
            pass
    return result


def _validated_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    supplied = dict(config or {})
    unknown = supplied.keys() - DEFAULT_CONFIG.keys()
    if unknown:
        raise ValueError(f"Unknown environmental configuration fields: {sorted(unknown)}")
    result = {**DEFAULT_CONFIG, **supplied}
    numeric = (
        "cpu_power_w", "cpu_utilization", "ram_power_w", "gpu_power_w",
        "gpu_utilization", "pue", "energy_low_factor", "energy_high_factor",
        "carbon_intensity_g_per_kwh", "carbon_intensity_low_g_per_kwh",
        "carbon_intensity_high_g_per_kwh",
    )
    for key in numeric:
        value = result[key]
        if value is None and key.startswith("carbon_intensity"):
            continue
        if isinstance(value, bool):
            raise ValueError(f"{key} must be a finite number")
        try:
            value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{key} must be a finite number") from error
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and non-negative")
        result[key] = value
    for key in ("cpu_utilization", "gpu_utilization"):
        if result[key] > 1:
            raise ValueError(f"{key} must be between 0 and 1")
    if result["pue"] < 1:
        raise ValueError("pue must be at least 1")
    if not (result["energy_low_factor"] <= 1 <= result["energy_high_factor"]):
        raise ValueError("Energy sensitivity factors must bracket 1")
    carbon = result["carbon_intensity_g_per_kwh"]
    if carbon is None:
        if any(result[key] is not None for key in (
            "carbon_intensity_low_g_per_kwh", "carbon_intensity_high_g_per_kwh"
        )):
            raise ValueError("Carbon intensity bounds need a central intensity")
        result["carbon_intensity_source"] = result["carbon_intensity_source"] or "not supplied"
    else:
        low = result["carbon_intensity_low_g_per_kwh"]
        high = result["carbon_intensity_high_g_per_kwh"]
        result["carbon_intensity_low_g_per_kwh"] = carbon if low is None else low
        result["carbon_intensity_high_g_per_kwh"] = carbon if high is None else high
        if not result["carbon_intensity_low_g_per_kwh"] <= carbon <= result["carbon_intensity_high_g_per_kwh"]:
            raise ValueError("Carbon intensity bounds must bracket the central intensity")
        result["carbon_intensity_source"] = result["carbon_intensity_source"] or (
            "User-supplied scenario; not claimed to be a measured regional factor"
        )
    return result


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


@contextmanager
def _log_lock(root: Path):
    """Serialize record and CSV writes across local training processes."""
    lock = root / ".tracking-lock"
    deadline = time.monotonic() + 15
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Tracking lock is busy: {lock}. If a writer crashed, verify no "
                    "writers remain before removing this empty lock directory."
                )
            time.sleep(0.02)
    try:
        yield
    finally:
        lock.rmdir()


class RunTracker:
    """Register, time and preserve one computational run, including failures.

    ``root`` is the log directory. ``metadata`` identifies the run and may carry
    additional JSON-serializable fields. ``config`` overrides DEFAULT_CONFIG.
    Use ``update(epochs_completed=..., validation_macro_f1=...)`` during a run.
    ``update(run_status="early-stopped")`` records successful early stopping.
    The finalized record is available as ``tracker.record`` after the context.

    Registrations and final records are immutable JSONL events. Individual JSON
    records and runs.csv contain the latest state, including registered runs
    whose process may have been killed before Python could finalize them.
    """

    def __init__(
        self, root: str | Path, metadata: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.root = Path(root)
        self.config = _validated_config(config)
        fields = _canonical_fields(metadata or {})
        experiment_id = fields.pop("experiment_id", None) or (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:12]
        )
        if not isinstance(experiment_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", experiment_id):
            raise ValueError("experiment_id must contain only letters, numbers, '.', '_' or '-'")
        forbidden = fields.keys() & _RESERVED
        if forbidden:
            raise ValueError(f"Tracker-owned metadata fields cannot be supplied: {sorted(forbidden)}")
        self.record = {**_METADATA_DEFAULTS, **fields, "experiment_id": experiment_id}
        if self.record["run_type"] not in _RUN_TYPES:
            raise ValueError(f"run_type must be one of {sorted(_RUN_TYPES)}")
        self.record["planned_run_type"] = self.record["run_type"]
        self.record["run_status"] = "registered"
        self.record["schema_version"] = 1
        self._entered = False
        self._finished = False
        self._start = None
        # Fail before starting computation if metadata cannot be preserved.
        _json_text(self.record)

    def _save(self, event: str | None = None) -> None:
        """Write one authoritative record and rebuild a latest-state CSV."""
        self.root.mkdir(parents=True, exist_ok=True)
        records_dir = self.root / "records"
        records_dir.mkdir(exist_ok=True)
        record_path = records_dir / f"{self.record['experiment_id']}.json"
        with _log_lock(self.root):
            if event == "registration" and record_path.exists():
                raise FileExistsError(f"experiment_id already exists: {self.record['experiment_id']}")
            _atomic_write(record_path, _json_text(self.record) + "\n")
            if event:
                target = "registrations.jsonl" if event == "registration" else "runs.jsonl"
                with (self.root / target).open("a", encoding="utf-8", newline="") as handle:
                    handle.write(_json_text(self.record) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
            rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(records_dir.glob("*.json"))]
            columns = list(dict.fromkeys(key for row in rows for key in row))
            buffer = io.StringIO(newline="")
            writer = csv.DictWriter(buffer, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: _json_text(value) if isinstance(value, (dict, list, tuple)) else value
                    for key, value in row.items()
                })
            _atomic_write(self.root / "runs.csv", buffer.getvalue())

    def __enter__(self) -> "RunTracker":
        if self._entered:
            raise RuntimeError("A RunTracker instance can only be entered once")
        self.record.update({
            "registered_at_utc": _utc_now(),
            "started_at_utc": None,
            "ended_at_utc": None,
            "runtime_seconds": None,
            "energy_kwh": None,
            "energy_kwh_low": None,
            "energy_kwh_high": None,
            "emissions_kgco2e": None,
            "emissions_kgco2e_low": None,
            "emissions_kgco2e_high": None,
            "measurement_method": "engineering_estimate",
            "measurement_status": "pending",
            "measurement_note": "Power and utilization are assumptions, not direct measurements. Range is sensitivity, not a confidence interval.",
            "carbon_intensity_g_per_kwh": self.config["carbon_intensity_g_per_kwh"],
            "carbon_intensity_source": self.config["carbon_intensity_source"],
            "hardware": _hardware(),
            "assumptions": dict(self.config),
            "tracking_version": "crisismmd-run-tracker-1",
        })
        self._save(event="registration")
        self._entered = True
        self.record["started_at_utc"] = _utc_now()
        self.record["run_status"] = "running"
        self._start = time.perf_counter()
        return self

    def update(self, **fields: Any) -> None:
        if not self._entered or self._finished:
            raise RuntimeError("update() must be called inside an active RunTracker context")
        fields = _canonical_fields(fields)
        forbidden = fields.keys() & _RESERVED
        if forbidden:
            raise ValueError(f"Tracker-owned fields cannot be updated: {sorted(forbidden)}")
        if "run_status" in fields and fields["run_status"] not in _TERMINAL_STATUSES:
            raise ValueError(f"run_status must be one of {sorted(_TERMINAL_STATUSES)}")
        if "run_type" in fields and fields["run_type"] not in _RUN_TYPES:
            raise ValueError(f"run_type must be one of {sorted(_RUN_TYPES)}")
        candidate = {**self.record, **fields}
        _json_text(candidate)
        self.record = candidate

    def _estimate(self, runtime_seconds: float) -> dict[str, Any]:
        cfg = self.config
        device = str(self.record.get("device", "cpu")).lower()
        gpu_requested = any(name in device for name in ("cuda", "gpu", "mps", "xpu"))
        if gpu_requested and (cfg["gpu_power_w"] <= 0 or cfg["gpu_utilization"] <= 0):
            return {
                "measurement_method": "unavailable",
                "measurement_status": "missing",
                "emissions_status": "missing_energy_measurement",
                "measurement_note": "Accelerator execution was declared, but no positive accelerator power/utilization assumptions were supplied; energy is not estimated from CPU alone.",
            }
        watts = (cfg["cpu_power_w"] * cfg["cpu_utilization"]
                 + cfg["gpu_power_w"] * cfg["gpu_utilization"] + cfg["ram_power_w"])
        energy = runtime_seconds / 3600.0 * watts * cfg["pue"] / 1000.0
        low = energy * cfg["energy_low_factor"]
        high = energy * cfg["energy_high_factor"]
        carbon = cfg["carbon_intensity_g_per_kwh"]
        return {
            "measurement_status": "estimated",
            "assumed_total_power_w_including_pue": watts * cfg["pue"],
            "energy_kwh": energy,
            "energy_kwh_low": low,
            "energy_kwh_high": high,
            "emissions_kgco2e": None if carbon is None else energy * carbon / 1000.0,
            "emissions_kgco2e_low": None if carbon is None else low * cfg["carbon_intensity_low_g_per_kwh"] / 1000.0,
            "emissions_kgco2e_high": None if carbon is None else high * cfg["carbon_intensity_high_g_per_kwh"] / 1000.0,
            "emissions_status": "missing_carbon_intensity" if carbon is None else "estimated",
        }

    def estimate_so_far(self) -> dict[str, Any]:
        """Return runtime and energy estimates without adding another run.

        After a failure has propagated out of the context, this returns the
        finalized elapsed interval. During execution it uses the current time.
        Missing inputs remain null, including an unspecified carbon intensity.
        """
        if not self._entered:
            raise RuntimeError("The run has not started")
        elapsed = self.record["runtime_seconds"] if self._finished else max(
            0.0, time.perf_counter() - self._start
        )
        return {
            "runtime_seconds": elapsed,
            "energy_kwh": None, "energy_kwh_low": None, "energy_kwh_high": None,
            "emissions_kgco2e": None, "emissions_kgco2e_low": None,
            "emissions_kgco2e_high": None,
            **self._estimate(elapsed),
        }

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        elapsed = max(0.0, time.perf_counter() - self._start)
        self.record["runtime_seconds"] = elapsed
        self.record["ended_at_utc"] = _utc_now()
        if exc_type is not None:
            self.record["run_status"] = "interrupted" if issubclass(exc_type, (KeyboardInterrupt, SystemExit)) else "failed"
            self.record["run_type"] = "failed"
            self.record["error_type"] = exc_type.__name__
            self.record["interruption_reason"] = str(exc_value)
        elif self.record["run_status"] == "running":
            self.record["run_status"] = "completed"
        if self.record["run_status"] in {"failed", "interrupted"}:
            self.record["run_type"] = "failed"
        self.record.update(self._estimate(elapsed))
        self._finished = True
        try:
            self._save(event="final")
        except Exception as logging_error:
            if exc_value is None:
                raise
            # Preserve the original training failure, but make the logging failure
            # visible; a registration remains even if finalization is impossible.
            if hasattr(exc_value, "add_note"):
                exc_value.add_note(f"RunTracker finalization also failed: {logging_error}")
            else:
                import warnings
                warnings.warn(f"RunTracker finalization also failed: {logging_error}", RuntimeWarning)
        return False
