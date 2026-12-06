"""Measure one full CPU training epoch and validation pass for Part A's CNN fusion."""
import argparse
import ctypes
import platform
import sys
import time
from pathlib import Path

import torch

from dataset import LABELS, encode_text, load_features, load_task
from energy import Run
from models import Classifier
from train import CONFIG, ROOT, configure, infer, job_id, pack_split, scores, train_epoch, write_json


def process_peak_bytes():
    if sys.platform == "win32":
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage")
            ]

        current_process = ctypes.windll.kernel32.GetCurrentProcess
        current_process.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
        get_memory.restype = wintypes.BOOL
        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not get_memory(current_process(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError()
        return counters.PeakWorkingSetSize, "GetProcessMemoryInfo.PeakWorkingSetSize"

    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024), "getrusage(RUSAGE_SELF).ru_maxrss"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT/"data")
    parser.add_argument("--out", type=Path, default=ROOT/"results")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("CPU thread count must be positive.")
    seed = 0
    experiment_id = job_id(args.out, "pilot-A-concat-cnn-cpu")
    with Run(experiment_id, part="A", task="binary", model="concat_cnn", seed=seed,
             stage="development", run_type="exploratory", activity="training", device="cpu",
             purpose="Time one full CPU training epoch and dev pass; measure process peak resident memory",
             cache="Prepared ResNet18 vectors; text encoding rebuilt in memory", run_dir=args.out/"runs",
             batch_size=CONFIG["batch_size"], n_train=9601) as run:
        start = time.perf_counter()
        with run.fixed():
            torch.set_num_threads(args.threads)
            torch.set_num_interop_threads(1)
            configure(seed)
            labels = list(LABELS["binary"])
            rows = load_task(args.data_root, "binary")
            index, features = load_features(args.data_root)
            vocab, text = encode_text(rows, max_length=CONFIG["max_tokens"], min_freq=CONFIG["min_freq"],
                                      max_vocab=CONFIG["max_vocab"])
            train = pack_split(rows["train"], *text["train"], index, features, labels)
            dev = pack_split(rows["dev"], *text["dev"], index, features, labels)
            model = Classifier("A", "concat_cnn", len(vocab), len(labels))
            optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
            weights = torch.ones(len(labels))
            order_gen = torch.Generator().manual_seed(39117+seed)
            mask_gen = torch.Generator().manual_seed(63581+seed)
            masks = {"complete": torch.ones(len(dev.rows), 2)}
        train_start = time.perf_counter()
        loss = train_epoch(model, train, optimizer, weights, "cpu", order_gen, mask_gen)
        dev_start = time.perf_counter()
        probabilities = infer(model, dev, masks, "cpu")["complete"]
        validation_f1 = scores(dev.labels.numpy(), probabilities, labels)["macro_f1"]
        end = time.perf_counter()
        peak, method = process_peak_bytes()
        record = {
            "experiment_id": experiment_id, "part": "A", "model": "concat_cnn", "seed": seed,
            "selection_use": "None. Standalone one-epoch feasibility benchmark after formal training.",
            "device": "cpu", "intraop_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(), "torch_version": str(torch.__version__),
            "os": platform.platform(), "hardware": run.record["hardware"],
            "training_pairs": len(train.rows), "validation_pairs": len(dev.rows),
            "batch_size": CONFIG["batch_size"], "epochs": 1,
            "input_and_setup_seconds": train_start-start, "training_epoch_seconds": dev_start-train_start,
            "validation_seconds": end-dev_start, "train_plus_validation_seconds": end-train_start,
            "total_seconds": end-start, "timing_scope": "Data loading through completed validation, excluding interpreter and library import.",
            "peak_process_rss_bytes": peak, "peak_process_rss_gib": peak/2**30,
            "memory_method": method, "memory_scope": "Peak resident memory of this process since launch; excludes OS and other processes.",
            "training_loss": loss, "validation_macro_f1": validation_f1,
        }
        write_json(args.out/"cpu_pilot.json", record)
        run.update(n_train=len(train.rows), examples_processed=len(train.rows)+len(dev.rows), epochs=1,
                   val_f1=validation_f1, trainable_params=sum(p.numel() for p in model.parameters()),
                   benchmark=record)
    print(f"CPU pilot: {record['training_epoch_seconds']:.2f}s training + {record['validation_seconds']:.2f}s dev; "
          f"{record['total_seconds']:.2f}s with setup; peak RSS {record['peak_process_rss_gib']:.3f} GiB.")


if __name__ == "__main__":
    main()
