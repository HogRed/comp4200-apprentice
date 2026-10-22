"""Run a notebook's definition cells so tests can use what the student wrote.

Cells tagged "export" (imports, functions, classes) are executed in order into one
namespace. Untagged cells, such as training loops and plots, are skipped.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import nbformat

EXPORT_TAG = "export"


def load_exports(notebook: str | Path) -> SimpleNamespace:
    """Execute only the code cells tagged "export" and return what they define.

    Args:
        notebook: Path to a .ipynb file.

    Returns:
        A namespace whose attributes are the names the exported cells defined.

    Raises:
        ValueError: if no code cell carries the "export" tag.

    Why this works: tests need the student's functions, not their training runs.
    Definition cells run in milliseconds, so the test suite stays fast.
    """
    path = Path(notebook)
    with open(path, encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
    namespace: dict = {"__name__": f"notebook_{path.stem}"}
    found = False
    for index, cell in enumerate(nb.cells):
        if cell.cell_type != "code" or EXPORT_TAG not in cell.metadata.get("tags", []):
            continue
        found = True
        # exec is the point of this module: it runs the notebook's own definition cells.
        exec(compile(cell.source, f"{path.name}[cell {index}]", "exec"), namespace)  # noqa: S102
    if not found:
        raise ValueError(f"{path} has no code cells tagged {EXPORT_TAG!r}")
    # Leave the namespace itself alone: it is every exported function's globals, and
    # code such as torch.autograd.Function.apply looks up __builtins__ there.
    return SimpleNamespace(**{k: v for k, v in namespace.items() if k != "__builtins__"})


def project_notebook(test_file: str | Path) -> Path:
    """Return the notebook a test file should load.

    Args:
        test_file: Usually `__file__` of the calling test.

    Returns:
        `project.ipynb` beside the test if it exists (the student's copy), otherwise
        `solution.ipynb` (the instructor's copy in the workshop repo).

    Raises:
        FileNotFoundError: if neither notebook exists.
    """
    here = Path(test_file).resolve().parent
    for name in ("project.ipynb", "solution.ipynb"):
        if (here / name).exists():
            return here / name
    raise FileNotFoundError(f"No project.ipynb or solution.ipynb in {here}")
