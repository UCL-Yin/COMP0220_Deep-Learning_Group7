"""Run the project checks with environmental accounting."""
import argparse
import importlib.metadata
import sys
from pathlib import Path

from .common import energy_config, write_json
from .tracking import RunTracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--tests", nargs="*", default=[])
    args = parser.parse_args()
    root = args.root.resolve()
    metadata = {"part": "A/B", "task": "framework_tests", "model": "unit_and_contract_tests",
                "run_type": "debug", "stage": "development", "device": "cpu", "seed": 0,
                "purpose": "Verify leakage controls, identity alignment, gradients, failure accounting and training contracts"}
    with RunTracker(root / "logs/environment", metadata, energy_config(root)) as tracker:
        import torch
        torch.set_num_threads(4)
        import pytest
        class TestSummary:
            collected = 0
            failed = 0
            def pytest_sessionfinish(self, session, exitstatus):
                self.collected = session.testscollected
                self.failed = session.testsfailed
        test_summary = TestSummary()
        targets = [str(root / "tests" / name) for name in args.tests] if args.tests else [str(root / "tests")]
        result = pytest.main([*targets, "-q", "--basetemp", str(root / "work/pytest_temp"), "-c", str(root / "pyproject.toml")], plugins=[test_summary])
        tracker.update(tests_collected=test_summary.collected, tests_failed=test_summary.failed)
        if result != 0:
            raise RuntimeError(f"Verification failed with pytest status {result}")
        tracker.update(tests_passed=True, test_files=args.tests or ["all"])
    versions = {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "numpy", "Pillow", "scikit-learn", "matplotlib", "psutil", "pytest")}
    write_json(root / "reports/verification.json", {"passed": True, "test_files": args.tests or ["all"],
                                                  "tests_collected": test_summary.collected, "tests_failed": test_summary.failed,
                                                  "python": sys.version, "versions": versions,
                                                  "experiment_id": tracker.record["experiment_id"]})


if __name__ == "__main__":
    main()
