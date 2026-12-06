"""Reuse the notebook's code (data, models, training loop, energy logger) from a plain Python script.

Only the notebook cells that define things are run, not the experiments. Each cell is found by a
line it contains, so the scripts keep working if cells are added or moved.
"""
import nbformat

DEFINITION_CELLS = [
    "def select_device",        # imports and device
    "DATA_DIR = Path",          # paths and fixed settings
    "HARNESS_VERSION =",        # energy assumptions
    "LOG_COLUMNS = [",          # start_run / end_run (energy logger)
    "def load_split",           # read the TSV files
    "def tokenize",             # tokeniser and vocabulary
    "class ImageFiles",         # load the cached image features
    "def make_tensors",         # build the datasets (logged as data preparation)
    "class TextCNN",            # models
    "def set_seed",             # training loop
    "def make_experiment_id",   # run_experiment
    "def compute_metrics",      # metrics
]


def load_notebook_code(notebook_path="CrisisMMD_Coursework.ipynb"):
    """Run the notebook's definition cells and return everything they define, as a dictionary."""
    code_cells = [cell.source for cell in nbformat.read(notebook_path, as_version=4).cells
                  if cell.cell_type == "code"]
    namespace = {"display": print}
    for marker in DEFINITION_CELLS:
        matching = [source for source in code_cells if marker in source]
        assert len(matching) == 1, f"expected exactly one notebook cell containing {marker!r}"
        exec(matching[0], namespace)
    return namespace
