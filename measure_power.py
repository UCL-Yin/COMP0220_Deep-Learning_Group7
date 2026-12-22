"""measure_power.py - one-off check of the energy assumption: measure the laptop's CPU power while a model trains.

The notebook estimates energy with an assumed CPU power (20 W at full use on the laptop) multiplied by
the measured CPU utilisation. Here macOS's `powermetrics` measures the real CPU power, once at rest
and once during one representative training run, so the assumption can be compared with a measurement.

powermetrics needs administrator rights: run this in a terminal from the repository root, with the
virtual environment active (README, Section 1), and type your password when asked.
    python measure_power.py

Plug the laptop in and close other apps first. Output: results/power_measurement.json
The training run is logged in results/experiment_log.csv like every other run.
"""
import json
import re
import subprocess
import time
from datetime import datetime

import torch

from notebook_code import load_notebook_code

IDLE_SECONDS = 30                                   # s: length of the at-rest measurement
SAMPLES_FILE = "results/powermetrics_samples.txt"   # raw powermetrics output, parsed by read_samples

nb = load_notebook_code()
config = json.load(open("results/A_selected_configs.json"))["fusion_cnn"]   # representative Part A model


def read_samples():
    """Return (time, CPU watts) for every powermetrics sample written so far."""
    samples = []
    sample_time = None
    for line in open(SAMPLES_FILE):
        header = re.search(r"Sampled system activity \((.+?)\)", line)
        power = re.search(r"^CPU Power: (\d+) mW", line)
        if header:
            sample_time = datetime.strptime(header.group(1), "%a %b %d %H:%M:%S %Y %z").timestamp()
        elif power and sample_time is not None:
            samples.append((sample_time, int(power.group(1)) / 1000))
    return samples


def mean_power(samples, start, end):
    """Mean CPU watts of the samples between start and end, and how many samples that was."""
    values = [watts for t, watts in samples if start <= t <= end]
    return sum(values) / len(values), len(values)


# 1. Start sampling CPU power once per second (asks for your password)
subprocess.run(["sudo", "-v"], check=True)
sampler = subprocess.Popen(["sudo", "powermetrics", "--samplers", "cpu_power", "-i", "1000",
                            "-o", SAMPLES_FILE])
time.sleep(3)

# 2. At rest
print(f"Measuring at rest for {IDLE_SECONDS} s...")
idle_start = time.time()
time.sleep(IDLE_SECONDS)
idle_end = time.time()

# 3. During one training run (same code and settings as the notebook's Part A fusion model, seed 0)
print("Measuring during training...")
run = nb["start_run"]("A_power_measurement_fusion_cnn_s0", part="A", task="informative", run_type="exploratory",
                      stage="development", model=config["model"], scaling="fixed", seed=0, config=config,
                      purpose="additional analysis: measure CPU power with powermetrics")
train_start = time.time()
nb["set_seed"](0)
model = nb["build_model"](config, "informative").to(nb["device"])
nb["train_model"](model, nb["data"]["informative"]["train"], nb["data"]["informative"]["dev"],
                  config["lr"], 0, nb["data"]["informative"]["num_classes"])
train_end = time.time()
logged = nb["end_run"](run, notes="powermetrics measurement run")

# 4. Stop sampling and compare
time.sleep(2)
subprocess.run(["sudo", "pkill", "-f", "powermetrics --samplers cpu_power"])
sampler.wait()

samples = read_samples()
idle_watts, idle_count = mean_power(samples, idle_start, idle_end)
train_watts, train_count = mean_power(samples, train_start, train_end)
utilisation = float(logged["cpu_utilisation"])
assumed_watts = nb["POWER_PROFILES"]["laptop"]["cpu_w"]["central"] * utilisation

result = {
    "idle_cpu_watts": round(idle_watts, 2), "idle_samples": idle_count,
    "training_cpu_watts": round(train_watts, 2), "training_samples": train_count,
    "training_extra_watts_over_idle": round(train_watts - idle_watts, 2),
    "measured_cpu_utilisation": utilisation,
    "assumed_cpu_watts_at_this_utilisation": round(assumed_watts, 2),
    "assumed_vs_measured_ratio": round(assumed_watts / train_watts, 2),
    "note": "powermetrics 'CPU Power' covers the CPU cores only (not memory, GPU or the rest of the laptop)",
}
# JSON: idle and training CPU watts (with sample counts), extra watts over idle, measured utilisation,
# assumed watts at that utilisation, assumed/measured ratio, and a note on what powermetrics covers
json.dump(result, open("results/power_measurement.json", "w"), indent=1)
print(json.dumps(result, indent=1))
