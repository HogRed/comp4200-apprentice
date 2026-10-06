"""Start-of-notebook setup: choose the mode and device, seed everything, print a banner.

from atelier import workbench
wb = workbench.start("week02")
wb.device, wb.mode, wb.cfg["batch_size"], wb.checkpoint("week02-cnn.pt")
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from atelier import checkpoints
from atelier.config import MODES, get_config

DEFAULT_SEED = 1851  # the year the course's story is set
MODE_ENV_VAR = "ATELIER_MODE"


@dataclass
class Workbench:
    """Everything a notebook needs to know about where and how it is running."""

    week: str
    mode: str
    device: torch.device
    seed: int
    cfg: dict

    def checkpoint(self, name: str) -> Path:
        """Return a local path to a provided checkpoint, downloading it on first use."""
        return checkpoints.fetch(name)


def resolve_mode(explicit: str | None = None) -> str:
    """Decide between "bench" and "manufacture".

    Args:
        explicit: A mode passed by the notebook, or None.

    Returns:
        The explicit mode if given, else `$ATELIER_MODE` if set and not blank,
        else "manufacture" when CUDA is present and "bench" otherwise.

    Raises:
        ValueError: if the requested mode is not one of MODES.
    """
    requested = explicit if explicit is not None else os.environ.get(MODE_ENV_VAR)
    if requested is None or not requested.strip():
        return "manufacture" if torch.cuda.is_available() else "bench"
    mode = requested.strip().lower()
    if mode not in MODES:
        raise ValueError(f"Unknown mode {requested!r}. Use one of: {', '.join(MODES)}")
    return mode


def pick_device() -> torch.device:
    """Return the best available device: CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    """Seed Python, NumPy, and PyTorch so a rerun gives the same numbers.

    Args:
        seed: The seed for all three generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # seeds the CPU generator and every CUDA/MPS device


def banner(wb: Workbench) -> str:
    """Return the one-line summary printed at the top of every notebook."""
    est = wb.cfg.get("est_minutes")
    est_text = f"about {est} min" if est is not None else "unknown"
    return (
        f"COMP-4200 · {wb.week} · mode: {wb.mode} · device: {wb.device.type} · "
        f"torch {torch.__version__} · seed {wb.seed} · est. runtime: {est_text}"
    )


def start(
    week: str, mode: str | None = None, seed: int = DEFAULT_SEED, quiet: bool = False
) -> Workbench:
    """Set up a notebook: resolve mode, load config, seed, pick device, print the banner.

    Args:
        week: Week key such as "week02".
        mode: "bench" or "manufacture"; None means use ATELIER_MODE or auto-detect.
        seed: Seed for random, numpy, and torch.
        quiet: Skip printing the banner (used by tests).

    Returns:
        A Workbench describing this run.
    """
    resolved = resolve_mode(mode)
    cfg = get_config(week, resolved)
    seed_everything(seed)
    wb = Workbench(week=week, mode=resolved, device=pick_device(), seed=seed, cfg=cfg)
    if not quiet:
        print(banner(wb))
    return wb
