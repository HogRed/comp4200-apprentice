"""Download, verify, and cache the pretrained weights the course provides.

A student whose training run dies at 2 a.m. calls `wb.checkpoint("week05-diffusion.pt")`
and continues from the provided weights instead of starting over.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

CACHE_ENV_VAR = "ATELIER_CACHE"


@dataclass(frozen=True)
class Checkpoint:
    """Where a checkpoint lives and the SHA-256 digest it must match."""

    url: str
    sha256: str


# Filled in as each Part's GitHub Release is published on the apprentice repo.
REGISTRY: dict[str, Checkpoint] = {}


def cache_dir() -> Path:
    """Return the checkpoint cache folder, creating it if needed.

    Returns:
        `$ATELIER_CACHE` if set, otherwise `~/.cache/comp4200`. On Colab, students point
        ATELIER_CACHE at Google Drive so checkpoints survive a disconnect.
    """
    override = os.environ.get(CACHE_ENV_VAR)
    root = Path(override) if override else Path.home() / ".cache" / "comp4200"
    root.mkdir(parents=True, exist_ok=True)
    return root


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, read in 1 MB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(name: str) -> Path:
    """Return a local, verified path to a registered checkpoint.

    Args:
        name: A key of `REGISTRY`, such as "week05-diffusion.pt".

    Returns:
        Path to the cached file.

    Raises:
        KeyError: if `name` is not registered.
        ValueError: if the downloaded file does not match its checksum.
    """
    if name not in REGISTRY:
        available = ", ".join(sorted(REGISTRY)) or "(none published yet)"
        raise KeyError(f"Unknown checkpoint {name!r}. Available: {available}")
    entry = REGISTRY[name]
    target = cache_dir() / name
    if target.exists() and sha256_of(target) == entry.sha256:
        return target

    # Download beside the target and rename only after the checksum passes, so an
    # interrupted or corrupted download is never mistaken for a good cached file.
    partial = target.with_name(target.name + ".part")
    try:
        urllib.request.urlretrieve(entry.url, partial)
        actual = sha256_of(partial)
        if actual != entry.sha256:
            raise ValueError(
                f"Checksum mismatch for {name}: expected {entry.sha256}, got {actual}. "
                "The download may be corrupted; run the cell again."
            )
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target
