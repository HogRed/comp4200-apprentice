"""Download, verify, and cache the pretrained weights the course provides.

A student whose training run dies at 2 a.m. calls `wb.checkpoint("week05-unet.pt")`
and continues from the provided weights instead of starting over.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

CACHE_ENV_VAR = "ATELIER_CACHE"


@dataclass(frozen=True)
class Checkpoint:
    """Where a checkpoint lives and the SHA-256 digest it must match.

    A `sha256` of None marks an entry whose file is registered but not uploaded yet: the course
    names it so notebooks and tests can refer to it, and `fetch` refuses it before downloading.
    """

    url: str
    sha256: str | None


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
    "week04-noise-mlp.pt": Checkpoint(
        url=f"{RELEASES}/part-1/week04-noise-mlp.pt",
        sha256="6a7c90d762c48adf9379f6f96fe83291b17ee3a010a36c1850e20e05b5b4c5c6",
    ),
    "week05-unet.pt": Checkpoint(
        url=f"{RELEASES}/part-1/week05-unet.pt",
        sha256="e18a304ed1e20fe321876fe8a3294d58172bca59a56998c8f4177021d161f6cb",
    ),
    # OpenAI's GPT-2 124M, converted from Hugging Face's model.safetensors by
    # tools/convert_gpt2.py (week 11).
    "gpt2-124M.pt": Checkpoint(
        url=f"{RELEASES}/part-3/gpt2-124M.pt",
        sha256="5f20683612e095b98000069d58fa8aa75185cdf684044ada3bc4d40f3ef11d1d",
    ),
    # GPT-2 355M (Hugging Face gpt2-medium), converted the same way (week 13).
    "gpt2-355M.pt": Checkpoint(
        url=f"{RELEASES}/part-3/gpt2-355M.pt",
        sha256="119468f8864836bd9e1ab4bc933399abd6d9313cceae9bc7f228caf9b432ee7f",
    ),
    # Week 15's Masterpiece: the COCO val2017 captions (CC BY 4.0, first five per photo). The
    # CLIP weights are not mirrored (their licence does not clearly allow it; week 15 spec §2):
    # teams download them from OpenAI with the kit's data.download_openai_vitb32.
    "coco-val2017-captions.json": Checkpoint(
        url=f"{RELEASES}/part-4/coco-val2017-captions.json",
        sha256="730af8003d497ec7cde844acccd2ab8f1ac7d4506dd830200422df160aa906c6",
    ),
}


def _reference_path() -> Path:
    """Where the recorded GPT-2 reference outputs live inside the installed package."""
    return Path(str(importlib.resources.files("atelier") / "data" / "gpt2_reference.json"))


def gpt2_reference() -> dict:
    """Return Hugging Face GPT-2's recorded outputs for week 11's prompt.

    Returns:
        A dict with "prompt", "prompt_ids", "top_ids", "top_logits" (the five highest logits at
        the last position) and "greedy_ids" (ten greedy tokens), written once on the
        instructor's machine by `tools/convert_gpt2.py --reference`.

    Raises:
        FileNotFoundError: if the reference has not been recorded yet.
    """
    path = _reference_path()
    if not path.is_file():
        raise FileNotFoundError(
            "The GPT-2 reference outputs are not recorded yet. Ask your instructor."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def is_pending(name: str) -> bool:
    """Return True if `name` is registered but its file has not been uploaded yet."""
    return name in REGISTRY and REGISTRY[name].sha256 is None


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
        name: A key of `REGISTRY`, such as "week05-unet.pt".

    Returns:
        Path to the cached file, in the cache's `provided/` folder. A student's own run saves
        to the cache folder itself under the same name, so keeping the course's copy apart
        means resuming never overwrites the student's weights.

    Raises:
        KeyError: if `name` is not registered.
        RuntimeError: if `name` is registered but not uploaded yet (nothing is downloaded).
        ValueError: if the downloaded file does not match its checksum.
    """
    if name not in REGISTRY:
        available = ", ".join(sorted(REGISTRY)) or "(none published yet)"
        raise KeyError(f"Unknown checkpoint {name!r}. Available: {available}")
    entry = REGISTRY[name]
    if entry.sha256 is None:
        # Why check before downloading: without a digest there is nothing to verify against,
        # and a half-gigabyte download that can only fail wastes a student's evening.
        raise RuntimeError(
            f"Checkpoint {name!r} is registered but not uploaded yet. "
            "Ask your instructor; the course will publish it before this week is taught."
        )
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
