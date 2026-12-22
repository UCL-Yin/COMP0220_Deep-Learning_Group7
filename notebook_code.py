"""notebook_code.py - reuse the notebook's code (data, models, training loop, energy logger) from a plain Python script.

Only the notebook cells that define things are run, not the experiments. Each cell is found by a
line it contains, so the scripts keep working if cells are added or moved.
"""
import ast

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


def find_cell(code_cells, marker):
    """The one code cell containing marker; fails loudly if a notebook edit made it missing or ambiguous."""
    matching = [source for source in code_cells if marker in source]
    assert len(matching) == 1, f"expected exactly one notebook cell containing {marker!r}"
    return matching[0]


def read_code_cells(notebook_path):
    """Source of every code cell, in notebook order."""
    return [cell.source for cell in nbformat.read(notebook_path, as_version=4).cells if cell.cell_type == "code"]


def load_notebook_code(notebook_path="CrisisMMD_Coursework.ipynb"):
    """Run the notebook's definition cells and return everything they define, as a dictionary."""
    code_cells = read_code_cells(notebook_path)
    namespace = {"display": print}
    for marker in DEFINITION_CELLS:
        exec(find_cell(code_cells, marker), namespace)
    return namespace


def is_definition(statement):
    """True for imports, functions, classes and UPPER_CASE constants: the parts of a cell that need no data."""
    if isinstance(statement, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
        return True
    if isinstance(statement, ast.Assign):
        return all(isinstance(target, ast.Name) and target.id.isupper() for target in statement.targets)
    return False


def load_definitions_only(markers, notebook_path="CrisisMMD_Coursework.ipynb", namespace=None):
    """Like load_notebook_code, but from each cell keep only its definitions (see is_definition).
    Nothing is loaded, trained or logged, so the unit tests in tests/ can run without the data."""
    code_cells = read_code_cells(notebook_path)
    namespace = {} if namespace is None else namespace
    for marker in markers:
        tree = ast.parse(find_cell(code_cells, marker))
        tree.body = [statement for statement in tree.body if is_definition(statement)]
        exec(compile(tree, marker, "exec"), namespace)
    return namespace
