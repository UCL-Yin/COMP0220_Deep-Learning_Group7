"""Run directly from this checkout without editable-install site hooks."""
from pathlib import Path
import runpy
import sys

def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    commands = {"download", "prepare", "features", "train", "evaluate", "pilot", "part_a", "analyze_a", "summarize", "verify"}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit("Usage: python run.py {" + ",".join(sorted(commands)) + "} [options]")
    command = sys.argv.pop(1)
    runpy.run_module("crisismmd." + command, run_name="__main__")


if __name__ == "__main__":
    main()
