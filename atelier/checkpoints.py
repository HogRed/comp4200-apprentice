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


RELEASES = "https://github.com/HogRed/comp4200-apprentice/releases/download"

# Filled in as each Part's GitHub Release is published on the apprentice repo.
REGISTRY: dict[str, Checkpoint] = {
    "week01-two-layer.pt": Checkpoint(
        url=f"{RELEASES}/part-1/week01-two-layer.pt",
        sha256="92e3e65813c192e2719220c1a4e965f431149b44a2b26f396d6e5f1d860635c1",
    ),
    "week02-lensnet.pt": Checkpoint(
        url=f"{RELEASES}/part-1/week02-lensnet.pt",
        sha256="249f8892754dd33ac87b9eca6a22bc9f45e829249aeec7abfcf78a8922fde7e6",
    ),
    "week03-resnet8.pt": Checkpoint(
        url=f"{RELEASES}/part-1/week03-resnet8.pt",
        sha256="0471dd8b8de28aefc7169033770b50edc018945cf7a57f5ad12e9fbe50b0d57c",
    ),
}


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
        Path to the cached file, in the cache's `provided/` folder. A student's own run saves
        to the cache folder itself under the same name, so keeping the course's copy apart
        means resuming never overwrites the student's weights.

    Raises:
        KeyError: if `name` is not registered.
        ValueError: if the downloaded file does not match its checksum.
    """
    if name not in REGISTRY:
        available = ", ".join(sorted(REGISTRY)) or "(none published yet)"
        raise KeyError(f"Unknown checkpoint {name!r}. Available: {available}")
    entry = REGISTRY[name]
    target = cache_dir() / "provided" / name
    target.parent.mkdir(exist_ok=True)
    if target.exists() and sha256_of(target) == entry.sha256:
        return target
    return download_verified(entry.url, entry.sha256, target)


def download_verified(url: str, sha256: str, target: Path) -> Path:
    """Download url to target, keeping it only if its SHA-256 digest matches.

    Args:
        url: Where to download from.
        sha256: The hex digest the file must have.
        target: Where the verified file ends up.

    Returns:
        target.

    Raises:
        urllib.error.URLError: if the download fails.
        ValueError: if the downloaded file does not match its checksum.
    """
    # Download beside the target and rename only after the checksum passes, so an
    # interrupted or corrupted download is never mistaken for a good cached file.
    partial = target.with_name(target.name + ".part")
    try:
        urllib.request.urlretrieve(url, partial)
        actual = sha256_of(partial)
        if actual != sha256:
            raise ValueError(
                f"Checksum mismatch for {target.name}: expected {sha256}, got {actual}. "
                "The download may be corrupted; run the cell again."
            )
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target
