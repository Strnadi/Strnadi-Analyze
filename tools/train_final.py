"""Train the recipe of an experiment on the labelled clips of ALL folds, and nothing else.

    python -m tools.train_final <experiment> [<experiment> ...]

`experiments/train_shipped_model.py` does the same for the one model the backend ships and then
overwrites `export/strnadi_classifier.onnx`. This is for every other final model (a detector, a
candidate that is still being compared): it writes `$STRNADI_WS/runs/<experiment>/final/` and
exports nothing. The experiment module must provide `make_model` and `settings`.

A lottery-ticket experiment (`DENSE_RUN`, `SPARSITY`, `MODEL_ARGUMENTS` instead of `make_model`)
takes its zeros from the FINAL model of its dense run, which therefore has to be trained first:

    python -m tools.train_final merged_49k_tags lottery_49k_sparse70
"""

import importlib
import os
import sys

from config import effective_run_name, workspace_path
from model.strnadnet_compressed import CompressedStrnadNet
from training.fit import train_final_model

if __name__ == '__main__':
    for experiment in sys.argv[1:]:
        recipe = importlib.import_module(f'experiments.{experiment}')
        print(
            train_final_model(
                getattr(recipe, 'RUN', experiment), recipe.make_model, recipe.settings
            )
        )
