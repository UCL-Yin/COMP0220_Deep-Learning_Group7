"""test_energy_log.py - the experiment log and energy arithmetic (adapted from Ian's tests/test_tracking.py).
The tests write to a temporary log, never to results/experiment_log.csv."""
import tempfile
import unittest
from pathlib import Path

from helpers import nb


class ExperimentLogTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.real_log_path = nb["LOG_PATH"]
        nb["LOG_PATH"] = Path(self.folder.name) / "experiment_log.csv"

    def tearDown(self):
        nb["LOG_PATH"] = self.real_log_path
        self.folder.cleanup()

    def start(self):
        return nb["start_run"]("test_run", part="A", task="informative", run_type="debug",
                               stage="development", model="image", scaling="data_x_runs")

    def test_run_is_registered_before_it_starts_and_completed_after(self):
        run = self.start()
        row = nb["read_log"]().iloc[0]
        self.assertEqual(row["status"], "interrupted")   # a crash would leave this trace
        self.assertEqual(row["energy_kwh"], "")

        nb["end_run"](run, val_macro_f1="0.5")
        row = nb["read_log"]().iloc[0]
        self.assertEqual(row["status"], "completed")
        self.assertGreaterEqual(float(row["energy_kwh"]), 0.0)
        self.assertEqual(float(row["carbon_g_per_kwh"]), 130.96)
        self.assertEqual(list(nb["read_log"]().columns), nb["LOG_COLUMNS"])

    def test_repeated_run_is_a_new_attempt_not_an_overwrite(self):
        nb["end_run"](self.start())
        nb["end_run"](self.start())
        log = nb["read_log"]()
        self.assertEqual(list(log["attempt"]), ["1", "2"])
        self.assertNotEqual(log.iloc[1]["rerun_reason"], "")

    def test_failed_run_keeps_its_row(self):
        run = self.start()
        nb["end_run"](run, status="failed", run_type="failed", notes="RuntimeError('x')")
        row = nb["read_log"]().iloc[0]
        self.assertEqual((row["status"], row["run_type"]), ("failed", "failed"))


class EnergyArithmeticTests(unittest.TestCase):
    def test_one_hour_at_full_cpu(self):
        # laptop: 20 W CPU + 3 W RAM; desktop: 65 W + 5 W (central values, PUE 1)
        self.assertAlmostEqual(nb["estimate_energy_kwh"](3600, 1.0, "central", "laptop"), 0.023)
        self.assertAlmostEqual(nb["estimate_energy_kwh"](3600, 1.0, "central", "desktop"), 0.070)
        self.assertAlmostEqual(nb["estimate_energy_kwh"](3600, 0.0, "central", "laptop"), 0.003)

    def test_range_comes_from_power_assumptions_not_the_carbon_factor(self):
        self.assertEqual(set(nb["CARBON_G_PER_KWH"].values()), {130.96})
        low, central, high = (nb["estimate_energy_kwh"](600, 0.5, level) for level in nb["LEVELS"])
        self.assertLess(low, central)
        self.assertLess(central, high)


if __name__ == "__main__":
    unittest.main()
