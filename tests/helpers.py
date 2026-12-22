"""helpers.py - load the notebook's functions and classes once for all tests, without loading data or training anything."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from notebook_code import load_definitions_only  # noqa: E402

# Notebook cells the tests need, each found by a line it contains
CELLS = [
    "def select_device",         # imports
    "DATA_DIR = Path",           # fixed settings (EMBED_DIM, MAX_TOKENS, LABEL_NAMES, ...)
    "HARNESS_VERSION =",         # power and carbon assumptions
    "LOG_COLUMNS = [",           # start_run / end_run
    "def load_split",            # reading the split files
    "def tokenize",              # tokeniser, vocabulary, encoding
    "class TextCNN",             # models
    "def set_seed",              # training loop and early stopping
    "def make_experiment_id",    # experiment IDs, class weights, resampling weights
    "def compute_metrics",       # metrics
    "def comparable_text",       # Part C2 event split and overlap checks
    "def state_index",           # Part C3 states and metrics
]

nb = load_definitions_only(CELLS, ROOT / "CrisisMMD_Coursework.ipynb",
                           namespace={"device": torch.device("cpu"), "display": print})
