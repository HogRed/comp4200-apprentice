"""Course datasets as plain tensors, sized by each week's config.

    from atelier import datasets
    x_train, y_train, x_val, y_val = datasets.mnist(wb.cfg)

Each function downloads its data once into the shared cache (see atelier.checkpoints),
then returns tensors. Wrapping them in a Dataset and DataLoader is left to the notebook,
because that is a skill the course teaches.

Week 6 adds two text sources: `master_zacharius()`, a vendored short story (Jules Verne, 1854,
Project Gutenberg #28657, public domain in the USA), and `gpt2_ranks()`, GPT-2's merge table.
Week 12 adds `sms_spam()`, the SMS Spam Collection (Almeida & Hidalgo 2011, UCI dataset 228,
CC BY 4.0), returned as a file path because reading it is part of the week's project.
Week 13 adds `instruction_data()`, the 1,100-entry instruction set from Raschka's
LLMs-from-scratch (LLMFS 7.2, Apache 2.0), also returned as a file path for the same reason.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import os
import urllib.error
import zipfile
from pathlib import Path

import torch

from atelier.checkpoints import RELEASES, cache_dir, download_verified

SUBSET_SEED = 1851

# The course mirror of CIFAR-10's original archive (https://www.cs.toronto.edu/~kriz/cifar.html),
# byte for byte. The original host took over 20 minutes to serve it to a CI runner; the mirror takes seconds.
CIFAR10_URL = f"{RELEASES}/datasets/cifar-10-python.tar.gz"
CIFAR10_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"

# EuroSAT (Helber et al. 2019, https://arxiv.org/abs/1709.00029): 27,000 Sentinel-2 tiles, 64x64 RGB,
# ten land-use classes. The course mirror holds the same bytes as torchvision's source, the
# Hugging Face copy below (md5 c8fa014336c82ac7804f0398fcb19387, which is torchvision's checksum).
EUROSAT_URL = f"{RELEASES}/datasets/EuroSAT.zip"
EUROSAT_FALLBACK_URL = (
    "https://huggingface.co/datasets/torchgeo/eurosat/resolve/"
    "c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip"
)
EUROSAT_SHA256 = "8ebea626349354c5328b142b96d0430e647051f26efc2dc974c843f25ecf70bd"
# Alphabetical, which is also the folder order inside the zip: the label is the index here.
EUROSAT_CLASSES = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)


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


def _fetch_cifar10_archive() -> None:
    """Put CIFAR-10's archive in the data folder from the course mirror, if it isn't there yet.

    torchvision finds a verified archive already in place and extracts it instead of
    downloading from the original host. If the mirror can't be reached, this prints a note
    and torchvision downloads from the original host as before.
    """
    folder = data_dir()
    archive = folder / "cifar-10-python.tar.gz"
    if archive.exists() or (folder / "cifar-10-batches-py").exists():
        return
    try:
        download_verified(CIFAR10_URL, CIFAR10_SHA256, archive)
    except urllib.error.URLError:
        print("Course mirror unreachable; downloading CIFAR-10 (170 MB) from the original host.")


def _load_cifar10_split(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Download one CIFAR-10 split once, then return its images and labels.

    Args:
        train: True for the 50,000-image training split, False for the 10,000-image test split.

    Returns:
        images (N, 3, 32, 32) uint8, channels first, and labels (N,) int64.
    """
    # Imported here so `import atelier` stays fast for weeks that never touch images.
    from torchvision.datasets import CIFAR10

    _fetch_cifar10_archive()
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


def _fetch_eurosat_archive() -> Path:
    """Put EuroSAT's zip in the data folder, trying the course mirror and then Hugging Face.

    Returns:
        Path to the checksum-verified EuroSAT.zip.

    Raises:
        urllib.error.URLError: if neither host can be reached.
        ValueError: if a download does not match its checksum.
    """
    archive = data_dir() / "EuroSAT.zip"
    if archive.exists():
        return archive
    try:
        return download_verified(EUROSAT_URL, EUROSAT_SHA256, archive)
    except urllib.error.URLError:
        print("Course mirror unreachable; downloading EuroSAT (94 MB) from the original host.")
    return download_verified(EUROSAT_FALLBACK_URL, EUROSAT_SHA256, archive)


def eurosat(cfg: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a class-balanced EuroSAT training and validation slice.

    Args:
        cfg: A week config with "per_class_train" and "per_class_val".

    Returns:
        x_train (10 * per_class_train, 3, 64, 64) uint8, y_train int64,
        x_val (10 * per_class_val, 3, 64, 64) uint8, y_val int64.
        Labels are indices into EUROSAT_CLASSES. The two slices never share an image.

    Raises:
        ValueError: if a class has fewer than per_class_train + per_class_val images.
    """
    n_train, n_val = cfg["per_class_train"], cfg["per_class_val"]
    cached = data_dir() / f"eurosat-{n_train}-{n_val}-{SUBSET_SEED}.pt"
    if cached.exists():
        return torch.load(cached, weights_only=True)  # a tuple of four plain tensors

    # Imported here so `import atelier` stays fast for weeks that never touch images.
    import numpy as np
    from PIL import Image

    generator = torch.Generator().manual_seed(SUBSET_SEED)  # one generator, classes in order
    images: dict[str, list[torch.Tensor]] = {"train": [], "val": []}
    labels: dict[str, list[int]] = {"train": [], "val": []}
    with zipfile.ZipFile(_fetch_eurosat_archive()) as archive:
        names = sorted(archive.namelist())
        for label, cls in enumerate(EUROSAT_CLASSES):
            files = [n for n in names if n.startswith(f"2750/{cls}/") and n.endswith(".jpg")]
            if len(files) < n_train + n_val:
                raise ValueError(
                    f"{cls} has {len(files)} images, need {n_train + n_val} "
                    "(per_class_train + per_class_val)"
                )
            order = torch.randperm(len(files), generator=generator).tolist()
            picks = {"train": order[:n_train], "val": order[n_train : n_train + n_val]}
            for split, indices in picks.items():
                for i in indices:
                    with archive.open(files[i]) as handle:
                        pixels = np.array(Image.open(handle).convert("RGB"))  # (64, 64, 3)
                    images[split].append(torch.from_numpy(pixels).permute(2, 0, 1))
                    labels[split].append(label)
    result = (
        torch.stack(images["train"]).contiguous(),  # (10 * n_train, 3, 64, 64)
        torch.tensor(labels["train"]),
        torch.stack(images["val"]).contiguous(),
        torch.tensor(labels["val"]),
    )
    torch.save(result, cached)
    return result


# Week 6. The story is vendored inside the package so it reads the same offline, on Colab, and in CI.
MASTER_ZACHARIUS_SHA256 = "a9ffa861da3820dc5e7fb2d4de32e69f200c6d81842b3fa2084b1099dfc6b66f"
GPT2_ENDOFTEXT = "<|endoftext|>"
GPT2_ENDOFTEXT_ID = 50256


def _story_bytes() -> bytes:
    """Return the raw bytes of the vendored story (tests monkeypatch this)."""
    return (importlib.resources.files("atelier") / "data" / "master_zacharius.txt").read_bytes()


def master_zacharius() -> str:
    """Return the text of "Master Zacharius", the corpus for week 6.

    Source: Jules Verne, "Maitre Zacharius" (1854), English translation from Project Gutenberg
    ebook #28657, public domain in the USA. The Gutenberg header and licence are removed and
    illustration markers dropped; the file keeps the title line through the last paragraph.

    Returns:
        The story, 70,909 characters, first line `MASTER ZACHARIUS`, one trailing newline.

    Raises:
        RuntimeError: if the vendored master_zacharius.txt does not match MASTER_ZACHARIUS_SHA256.

    Why this works: the file is read as bytes and decoded as UTF-8 always, never with the
    machine's locale (cp1252 on Windows would change every count), and CRLF is normalized
    first, so a Windows checkout gives the same text. The checksum then pins that text exactly.
    """
    raw = _story_bytes().replace(b"\r\n", b"\n")  # a git checkout on Windows may add \r
    if hashlib.sha256(raw).hexdigest() != MASTER_ZACHARIUS_SHA256:
        raise RuntimeError(
            "atelier/data/master_zacharius.txt does not match its checksum; "
            "reinstall the atelier package or restore the file."
        )
    return raw.decode("utf-8")


def gpt2_ranks() -> dict[bytes, int]:
    """Return GPT-2's byte-level BPE merge table: token bytes mapped to rank.

    Returns:
        50,256 entries; the rank of each token is also its id. `<|endoftext|>` (50256) is
        separate, see GPT2_ENDOFTEXT_ID.

    Raises:
        ImportError: if tiktoken is not installed.

    Why this works: tiktoken downloads and checksums the table on first use. The cache goes
    under the shared atelier cache unless TIKTOKEN_CACHE_DIR is already set. The import is
    inside the function so `atelier` still imports where tiktoken is absent.
    """
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(cache_dir() / "tiktoken"))
    from tiktoken_ext import openai_public

    return openai_public.gpt2()["mergeable_ranks"]


# Week 12. SMS Spam Collection (Almeida & Hidalgo 2011, https://doi.org/10.24432/C5CC84, CC BY 4.0):
# 5,574 labelled text messages. The course mirror holds UCI's zip byte for byte.
SMS_SPAM_URL = f"{RELEASES}/datasets/sms_spam_collection.zip"
SMS_SPAM_FALLBACK_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SMS_SPAM_SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"


def sms_spam() -> Path:
    """Return the path of the SMS Spam Collection file, downloading it once.

    Returns:
        Path to `SMSSpamCollection`: one message per line, `ham` or `spam`, a tab, then the text
        (UTF-8, 5,574 lines).

    Raises:
        urllib.error.URLError: if neither the course mirror nor UCI can be reached.
        ValueError: if a download does not match its checksum.
    """
    folder = data_dir() / "sms_spam"
    path = folder / "SMSSpamCollection"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "sms_spam_collection.zip"
    try:
        download_verified(SMS_SPAM_URL, SMS_SPAM_SHA256, archive)
    except urllib.error.URLError:
        print(
            "Course mirror unreachable; downloading the SMS Spam Collection from the original host."
        )
        download_verified(SMS_SPAM_FALLBACK_URL, SMS_SPAM_SHA256, archive)
    with zipfile.ZipFile(archive) as zipped:
        zipped.extract("SMSSpamCollection", folder)
    archive.unlink()
    return path


# Week 13. The 1,100-entry instruction dataset from Raschka's LLMs-from-scratch (LLMFS 7.2,
# Apache 2.0). The course mirror holds the file byte for byte.
INSTRUCTION_DATA_URL = f"{RELEASES}/datasets/instruction-data.json"
INSTRUCTION_DATA_FALLBACK_URL = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/"
    "ch07/01_main-chapter-code/instruction-data.json"
)
INSTRUCTION_DATA_SHA256 = "7e09a9af353722ca15c18bc580f093f9c39d3178335a75177319cb1e1d163944"


def instruction_data() -> Path:
    """Return the path of the instruction dataset, downloading it once.

    Returns:
        Path to `instruction-data.json`: a JSON list of 1,100 objects with `instruction`,
        `input` and `output` strings.

    Raises:
        urllib.error.URLError: if neither the course mirror nor GitHub can be reached.
        ValueError: if a download does not match its checksum.
    """
    folder = data_dir() / "instruction_data"
    path = folder / "instruction-data.json"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    try:
        download_verified(INSTRUCTION_DATA_URL, INSTRUCTION_DATA_SHA256, path)
    except urllib.error.URLError:
        print("Course mirror unreachable; downloading the instruction data from the original host.")
        download_verified(INSTRUCTION_DATA_FALLBACK_URL, INSTRUCTION_DATA_SHA256, path)
    return path
