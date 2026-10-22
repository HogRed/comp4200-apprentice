"""Course datasets as plain tensors, sized by each week's config.

    from atelier import datasets
    x_train, y_train, x_val, y_val = datasets.mnist(wb.cfg)

Each function downloads its data once into the shared cache (see atelier.checkpoints),
then returns tensors. Wrapping them in a Dataset and DataLoader is left to the notebook,
because that is a skill the course teaches.
"""

from __future__ import annotations

from pathlib import Path

import torch

from atelier.checkpoints import cache_dir

SUBSET_SEED = 1851


def data_dir() -> Path:
    """Return the dataset folder inside the shared cache, creating it if needed."""
    path = cache_dir() / "datasets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _subset(
    x: torch.Tensor, y: torch.Tensor, n: int, seed: int, name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return n (x, y) rows chosen by a seeded shuffle; all rows if n is larger.

    Args:
        x: Examples, first axis is N.
        y: Labels, (N,).
        n: How many rows to keep.
        seed: Seed for the shuffle, so every student gets the same subset.
        name: Config key, used in the error message.

    Returns:
        The chosen rows of x and y, still paired.

    Raises:
        ValueError: if n is not positive.
    """
    if n <= 0:
        raise ValueError(f"{name} must be positive, got {n}")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(x), generator=generator)[: min(n, len(x))]  # (n,)
    return x[order], y[order]


def _load_mnist_split(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Download one MNIST split once, then return its images and labels.

    Args:
        train: True for the 60,000-image training split, False for the 10,000-image test split.

    Returns:
        images (N, 28, 28) uint8 and labels (N,) int64.
    """
    # Imported here so `import atelier` stays fast for weeks that never touch images.
    from torchvision.datasets import MNIST

    split = MNIST(root=data_dir(), train=train, download=True)
    return split.data, split.targets


def mnist(cfg: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return MNIST training and validation tensors, sized for this run.

    Args:
        cfg: A week config with "n_train" and "n_val".

    Returns:
        x_train (n_train, 28, 28) uint8, y_train (n_train,) int64,
        x_val (n_val, 28, 28) uint8, y_val (n_val,) int64.
        Validation rows come from MNIST's test split, so they never overlap training rows.
    """
    x_train, y_train = _subset(
        *_load_mnist_split(train=True), cfg["n_train"], SUBSET_SEED, "n_train"
    )
    x_val, y_val = _subset(*_load_mnist_split(train=False), cfg["n_val"], SUBSET_SEED + 1, "n_val")
    return x_train, y_train, x_val, y_val


def _load_cifar10_split(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Download one CIFAR-10 split once, then return its images and labels.

    Args:
        train: True for the 50,000-image training split, False for the 10,000-image test split.

    Returns:
        images (N, 3, 32, 32) uint8, channels first, and labels (N,) int64.
    """
    # Imported here so `import atelier` stays fast for weeks that never touch images.
    from torchvision.datasets import CIFAR10

    split = CIFAR10(root=data_dir(), train=train, download=True)
    # CIFAR stores pixels as (N, H, W, C); PyTorch convolutions want (N, C, H, W).
    # .contiguous() makes the permuted view a real copy so later slicing stays fast.
    images = torch.from_numpy(split.data).permute(0, 3, 1, 2).contiguous()  # (N, 3, 32, 32)
    return images, torch.tensor(split.targets)


def cifar10(cfg: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return CIFAR-10 training and validation tensors, sized for this run.

    Args:
        cfg: A week config with "n_train" and "n_val".

    Returns:
        x_train (n_train, 3, 32, 32) uint8, y_train (n_train,) int64,
        x_val (n_val, 3, 32, 32) uint8, y_val (n_val,) int64.
        Validation rows come from CIFAR-10's test split, so they never overlap training rows.
    """
    x_train, y_train = _subset(
        *_load_cifar10_split(train=True), cfg["n_train"], SUBSET_SEED, "n_train"
    )
    x_val, y_val = _subset(
        *_load_cifar10_split(train=False), cfg["n_val"], SUBSET_SEED + 1, "n_val"
    )
    return x_train, y_train, x_val, y_val
