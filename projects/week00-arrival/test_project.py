"""Public tests for week 0. Run: uv run pytest projects/week00-arrival"""

import torch

from atelier.nbimport import load_exports, project_notebook

nb = load_exports(project_notebook(__file__))


def test_describes_a_float_matrix() -> None:
    assert nb.describe_tensor(torch.zeros(2, 3)) == "shape=(2, 3) dtype=float32 device=cpu"


def test_describes_an_integer_scalar() -> None:
    assert nb.describe_tensor(torch.tensor(7)) == "shape=() dtype=int64 device=cpu"
