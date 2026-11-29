"""Check preservation of failed runs and physical unit conversions."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from crisismmd.tracking import RunTracker


class RunTrackerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def finals(self):
        return [json.loads(line) for line in (self.root / "runs.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_registration_exists_before_work_and_failure_is_preserved(self):
        with self.assertRaisesRegex(RuntimeError, "deliberate failure"):
            with patch("crisismmd.tracking.time.perf_counter", side_effect=[10.0, 70.0]):
                with RunTracker(self.root, {"experiment_id": "failed-1", "run_type": "final", "seed": 2}) as tracker:
                    registration = json.loads((self.root / "registrations.jsonl").read_text(encoding="utf-8"))
                    self.assertEqual(registration["run_status"], "registered")
                    self.assertIsNone(registration["energy_kwh"])
                    self.assertTrue((self.root / "runs.csv").exists())
                    tracker.update(epochs_completed=2, validation_macro_f1=0.6)
                    raise RuntimeError("deliberate failure")
        record = self.finals()[0]
        self.assertEqual(record["run_status"], "failed")
        self.assertEqual(record["planned_run_type"], "final")
        self.assertEqual(record["run_type"], "failed")
        self.assertEqual(record["epochs_completed"], 2)
        self.assertEqual(record["runtime_seconds"], 60)
        self.assertGreater(record["energy_kwh"], 0)
        self.assertEqual(record["interruption_reason"], "deliberate failure")

    def test_watts_hours_kwh_and_grams_to_kg(self):
        config = {
            "cpu_power_w": 100, "cpu_utilization": 0.5, "ram_power_w": 10,
            "pue": 1.2, "energy_low_factor": 0.5, "energy_high_factor": 2,
            "carbon_intensity_g_per_kwh": 400,
            "carbon_intensity_low_g_per_kwh": 300,
            "carbon_intensity_high_g_per_kwh": 500,
            "carbon_intensity_source": "explicit test scenario",
        }
        with patch("crisismmd.tracking.time.perf_counter", side_effect=[0.0, 7200.0]):
            with RunTracker(self.root, {"experiment_id": "units"}, config) as tracker:
                tracker.update(run_status="early-stopped", val_macro_f1=0.7)
        record = self.finals()[0]
        # 2 h * (100 W * 0.5 + 10 W) * 1.2 / 1000 = 0.144 kWh.
        self.assertAlmostEqual(record["energy_kwh"], 0.144)
        self.assertAlmostEqual(record["emissions_kgco2e"], 0.0576)
        self.assertAlmostEqual(record["emissions_kgco2e_low"], 0.0216)
        self.assertAlmostEqual(record["emissions_kgco2e_high"], 0.144)
        self.assertEqual(record["run_status"], "early-stopped")
        self.assertEqual(record["validation_macro_f1"], 0.7)

    def test_missing_carbon_remains_null_and_csv_keeps_all_runs(self):
        for experiment_id in ("first", "second"):
            with RunTracker(self.root, {"experiment_id": experiment_id}):
                pass
        for record in self.finals():
            self.assertIsNone(record["emissions_kgco2e"])
            self.assertIsNone(record["carbon_intensity_g_per_kwh"])
            self.assertEqual(record["emissions_status"], "missing_carbon_intensity")
            self.assertEqual(record["measurement_method"], "engineering_estimate")
        with (self.root / "runs.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual({row["experiment_id"] for row in rows}, {"first", "second"})
        self.assertTrue(all(row["emissions_kgco2e"] == "" for row in rows))

    def test_accelerator_is_not_silently_estimated_as_cpu(self):
        with RunTracker(self.root, {"experiment_id": "gpu", "device": "cuda:0"}):
            pass
        record = self.finals()[0]
        self.assertEqual(record["measurement_status"], "missing")
        self.assertIsNone(record["energy_kwh"])
        self.assertIsNone(record["emissions_kgco2e"])

    def test_interrupt_is_recorded_and_propagated(self):
        with self.assertRaises(KeyboardInterrupt):
            with RunTracker(self.root, {"experiment_id": "interrupted"}):
                raise KeyboardInterrupt("stop requested")
        record = self.finals()[0]
        self.assertEqual(record["run_status"], "interrupted")
        self.assertEqual(record["run_type"], "failed")

    def test_duplicate_id_does_not_replace_existing_record(self):
        with RunTracker(self.root, {"experiment_id": "same"}):
            pass
        before = (self.root / "records" / "same.json").read_text(encoding="utf-8")
        with self.assertRaises(FileExistsError):
            with RunTracker(self.root, {"experiment_id": "same"}):
                self.fail("duplicate context must not execute")
        self.assertEqual((self.root / "records" / "same.json").read_text(encoding="utf-8"), before)
        self.assertEqual(len(self.finals()), 1)

    def test_invalid_scenario_rejected_before_run(self):
        for config in (
            {"cpu_utilization": 1.1}, {"pue": 0.8},
            {"carbon_intensity_g_per_kwh": -1},
            {"energy_low_factor": 2}, {"cpu_power_w": float("nan")},
            {"carbon_intensity_low_g_per_kwh": 100},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                RunTracker(self.root, config=config)
        self.assertFalse((self.root / "registrations.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
