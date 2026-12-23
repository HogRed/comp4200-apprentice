"""Given code for stage 2: the photos, the fixed split, the captions and CLIP's preprocessing.

This file is the same in the kit and in the reference. It reads only paths you pass in, and it
needs torch and Pillow, nothing else outside Python's standard library.

- `download_val2017(cache)`: COCO's 5,000 val2017 photos, from COCO's own site.
- `make_split(ids)` / `load_split(path)`: 4,000 train, 500 validation, 500 test photo ids.
- `slim_captions(ann_zip)` / `load_captions(path)`: the first five captions of each photo.
- `training_pairs(split, captions)`: every (train photo id, caption) pair, 20,000 of them.
- `preprocess(image)`: one photo -> (3, 224, 224), as OpenAI's CLIP code prepares it.
- `embed_all(model, cache)`: every photo through your image encoder once -> (5000, 512).
- `download_openai_vitb32(cache)` / `convert_openai_vitb32(path)`: OpenAI's CLIP ViT-B/32
  file from OpenAI's own URL, and its image half as a plain state dict in OpenAI's names.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import urllib.request
import warnings
import zipfile
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor, nn

# Plain http: COCO's image host serves https with a certificate for another name (checked
# 2026-12-21), so the download is protected by the SHA-256 check below, not by the connection.
VAL2017_URL = "http://images.cocodataset.org/zips/val2017.zip"
# SHA-256 of the val2017.zip the course built and tested with (815,585,330 bytes), hashed with
# hashlib from the instructor's copy on 2026-12-21.
VAL2017_SHA256 = "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"
# OpenAI's CLIP ViT-B/32 (354 MB), the URL in clip/clip.py's _MODELS table
# (https://github.com/openai/CLIP/blob/main/clip/clip.py, opened 2026-12-21). The folder name in
# the URL is the file's SHA-256; OpenAI's own `_download` checks it the same way.
OPENAI_VITB32_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
OPENAI_VITB32_URL = (
    f"https://openaipublic.azureedge.net/clip/models/{OPENAI_VITB32_SHA256}/ViT-B-32.pt"
)
CAPTIONS_MEMBER = "annotations/captions_val2017.json"  # inside COCO's annotations zip
SPLIT_SEED = 1851
SPLIT_SIZES = {"train": 4000, "validation": 500, "test": 500}
CAPTIONS_PER_PHOTO = 5

# CLIP's preprocessing, from OpenAI's clip/clip.py `_transform`: bicubic resize of the short
# side to 224, centre crop to 224 x 224, then this mean and standard deviation per colour.
IMAGE_SIZE = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# COCO's terms of use (https://cocodataset.org/#termsofuse, opened 2026-12-21).
COCO_ATTRIBUTION = (
    "Captions from the COCO dataset (Lin et al. 2014, 'Microsoft COCO: Common Objects in "
    "Context'; captions: Chen et al. 2015, 'Microsoft COCO Captions: Data Collection and "
    "Evaluation Server'), file "
    "annotations/captions_val2017.json. The annotations belong to the COCO "
    "Consortium and are licensed under a Creative Commons Attribution 4.0 License "
    "(https://creativecommons.org/licenses/by/4.0/legalcode); terms at "
    "https://cocodataset.org/#termsofuse. Changes: only the first five captions of each photo "
    "(in annotation id order) are kept, with runs of whitespace collapsed to one space. The "
    "photos are not included: the COCO Consortium does not own their copyright, and their use "
    "must follow the Flickr Terms of Use."
)


# --- photos ------------------------------------------------------------------------------


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, read 1 MB at a time.

    Args:
        path: The file.

    Returns:
        Its SHA-256 as 64 hexadecimal characters, the form `VAL2017_SHA256` is written in.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_checked(url: str, target: Path, sha256: str, size: str) -> Path:
    """Download url to target once, and check its SHA-256 (the two downloads below use this).

    Args:
        url: Where the file comes from.
        target: Where it goes. Its folder is created if missing.
        sha256: The SHA-256 the file must have.
        size: Its size in words, for the progress line (such as "815 MB").

    Returns:
        target. If a good copy is already there, nothing is downloaded.

    Raises:
        ValueError: if the cached file or the download does not have the expected SHA-256
            (a cut-off or changed file). A bad download is deleted; a bad cached file is left
            for you to delete.

    Why this works: the file is saved as `<name>.part` and renamed only after its SHA-256
    matches, so a download cut off half way, or a file changed on the way, is never mistaken
    for the real one. A cached copy is checked the same way.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256_of(target) != sha256:
            raise ValueError(
                f"{target} is not the expected {target.name} (SHA-256 mismatch). "
                "Delete it and run the cell again to download a fresh copy."
            )
        return target
    partial = target.with_name(target.name + ".part")
    try:
        print(f"Downloading {url} ({size}) to {target} ...", flush=True)
        urllib.request.urlretrieve(url, partial)
        actual = sha256_of(partial)
        if actual != sha256:
            raise ValueError(
                f"The download from {url} has SHA-256 {actual}, expected {sha256}; "
                "it may be cut off. Run the cell again."
            )
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def download_val2017(cache: Path) -> Path:
    """Download COCO's val2017 photos (815 MB, 5,000 JPEGs) into cache, once, and check them.

    Args:
        cache: A folder, such as your Drive folder on Colab. Created if missing.

    Returns:
        The path of `val2017.zip` in cache. If a good copy is already there, nothing is
        downloaded.

    Raises:
        ValueError: if the cached file or the download does not have the expected SHA-256
            (a cut-off or changed file, for example over plain http). A bad download is
            deleted; a bad cached file is left for you to delete.
    """
    return download_checked(VAL2017_URL, Path(cache) / "val2017.zip", VAL2017_SHA256, "815 MB")


def photo_names(archive: zipfile.ZipFile) -> dict[int, str]:
    """Map each photo id to its file name inside the val2017 zip.

    Args:
        archive: The open val2017 zip.

    Returns:
        {image id: name}; "val2017/000000000139.jpg" has id 139.
    """
    return {int(Path(n).stem): n for n in archive.namelist() if n.endswith(".jpg")}


def preprocess(image: Image.Image) -> Tensor:
    """Prepare one photo for CLIP's image encoder, as OpenAI's `clip.load` does.

    Args:
        image: Any Pillow image (any size; RGB or grey).

    Returns:
        (3, 224, 224) float32: the short side resized to 224 (bicubic), the centre 224 x 224
        cut out, values scaled to [0, 1], then CLIP's mean subtracted and its standard
        deviation divided, one colour at a time.

    Why this works: the encoder's weights were trained on photos prepared exactly this way, so
    any other resize, crop or scale gives vectors it was never trained to make. The steps and
    their order (resize, crop, then RGB) are torchvision's, which OpenAI's code calls.
    """
    w, h = image.size
    short, long = min(w, h), max(w, h)
    new_long = int(IMAGE_SIZE * long / short)  # torchvision rounds the long side down
    new_w, new_h = (IMAGE_SIZE, new_long) if w <= h else (new_long, IMAGE_SIZE)
    image = image.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = round((new_w - IMAGE_SIZE) / 2.0)
    top = round((new_h - IMAGE_SIZE) / 2.0)
    image = image.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE)).convert("RGB")
    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    pixels = pixels.view(IMAGE_SIZE, IMAGE_SIZE, 3).permute(2, 0, 1)  # (H, W, 3) -> (3, H, W)
    return clip_normalise(pixels.float() / 255)


def clip_normalise(pixels: Tensor) -> Tensor:
    """Subtract CLIP's mean and divide by its standard deviation, one colour at a time.

    Args:
        pixels: (3, H, W) or (B, 3, H, W), values in [0, 1].

    Returns:
        A tensor of the same shape, as CLIP's encoder expects.

    Why this works: the mean and standard deviation, viewed as (3, 1, 1), line up with the
    colour axis and broadcast over every row and column (and over B), so each colour is
    shifted and scaled by its own two numbers, the ones CLIP's training photos were.
    """
    mean = torch.tensor(CLIP_MEAN).view(3, 1, 1)  # (3, 1, 1) broadcasts over H, W
    std = torch.tensor(CLIP_STD).view(3, 1, 1)
    return (pixels - mean) / std


def embed_all(model: nn.Module, cache: Path, batch: int = 50, ids: list[int] | None = None) -> dict:
    """Run every val2017 photo through an image encoder once.

    Args:
        model: Your loaded CLIP ViT: (B, 3, 224, 224) -> (B, 512).
        cache: The folder holding (or to hold) `val2017.zip`; downloaded if absent.
        batch: Photos per forward pass. 50 fits a T4 and a laptop.
        ids: Only these photo ids, in this order. Default: all 5,000, sorted by id.

    Returns:
        {"ids": list of ints, "vectors": (N, 512) float32 on the CPU}; row n is ids[n]. Save it
        with torch.save to `clip_vectors.pt` (about 10 MB) so training never opens a photo.
    """
    path = download_val2017(cache)
    first = next(model.parameters())
    model.eval()
    rows = []
    with zipfile.ZipFile(path) as archive:
        names = photo_names(archive)
        wanted = sorted(names) if ids is None else list(ids)
        with torch.no_grad():
            for start in range(0, len(wanted), batch):
                if start // 1000 != (start - batch) // 1000:  # passed a 1,000 (or the start)
                    print(f"embedded {start} of {len(wanted)} photos", flush=True)
                chunk = wanted[start : start + batch]
                x = torch.stack(
                    [preprocess(Image.open(io.BytesIO(archive.read(names[i])))) for i in chunk]
                )  # (B, 3, 224, 224)
                out = model(x.to(device=first.device, dtype=first.dtype))  # (B, 512)
                rows.append(out.float().cpu())
    return {"ids": wanted, "vectors": torch.cat(rows)}


# --- the CLIP weights --------------------------------------------------------------------


def download_openai_vitb32(cache: Path) -> Path:
    """Download OpenAI's CLIP ViT-B/32 file (354 MB) into cache, once, and check it.

    Args:
        cache: A folder, such as your Drive folder on Colab. Created if missing.

    Returns:
        The path of `ViT-B-32.pt` in cache. A good cached copy is not downloaded again.

    Raises:
        ValueError: if the cached file or the download does not have the SHA-256 written in
            OpenAI's URL. A bad download is deleted; a bad cached file is left for you to delete.

    The course does not mirror these weights: OpenAI's MIT licence names the code ("the
    Software"), not the weights, so each team downloads them from OpenAI.
    """
    return download_checked(
        OPENAI_VITB32_URL, Path(cache) / "ViT-B-32.pt", OPENAI_VITB32_SHA256, "354 MB"
    )


def convert_openai_vitb32(path: Path) -> dict[str, Tensor]:
    """Read OpenAI's `ViT-B-32.pt` and keep its image half, in OpenAI's own names.

    Args:
        path: OpenAI's file, as `download_openai_vitb32` returns.

    Returns:
        {name: tensor} for the image encoder only, the `visual.` prefix removed
        ("conv1.weight", "transformer.resblocks.0.attn.in_proj_weight", ..., "proj"):
        87,849,216 numbers, in OpenAI's dtypes: float16, except the 54 LayerNorm, class and
        position tensors (79,104 numbers), which are float32. Pass it to your
        `load_clip_visual`. Save it with torch.save (about 176 MB) to skip this step next time.

    Why this works: OpenAI's file is a TorchScript archive (the model's code and weights in
    one zip); `torch.jit.load` opens it and `state_dict()` lists every weight under the names
    of OpenAI's `model.py`, the text encoder's included. The image encoder's names all start
    with `visual.`, so keeping those keeps exactly the half the captioner uses.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # torch 2.x marks torch.jit deprecated
        archive = torch.jit.load(str(path), map_location="cpu")
    return {
        name.removeprefix("visual."): tensor.detach().clone()
        for name, tensor in archive.state_dict().items()
        if name.startswith("visual.")
    }


# --- the split ---------------------------------------------------------------------------


def make_split(ids: list[int], seed: int = SPLIT_SEED) -> dict[str, list[int]]:
    """Cut the photo ids into train, validation and test, the same way for every team.

    Args:
        ids: All 5,000 val2017 photo ids, in any order.
        seed: The shuffle's seed.

    Returns:
        {"train": 4,000 ids, "validation": 500, "test": 500}.

    Why this works: sorting first makes the order independent of how the ids were listed, and
    `random.Random(seed).shuffle` gives the same order on every computer and Python version.
    """
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    if len(order) != sum(SPLIT_SIZES.values()):
        raise ValueError(f"expected {sum(SPLIT_SIZES.values())} photo ids, got {len(order)}")
    split, start = {}, 0
    for name, size in SPLIT_SIZES.items():
        split[name] = order[start : start + size]
        start += size
    return split


def load_split(path: Path) -> dict[str, list[int]]:
    """Read the kit's `split_val2017.json`.

    Args:
        path: The file: {"seed": 1851, "train": [...], "validation": [...], "test": [...]}.

    Returns:
        {"train": [...], "validation": [...], "test": [...]} as lists of ints.

    Raises:
        ValueError: if a photo id is in more than one part (a test photo seen in training
            would make the test score meaningless).
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    split = {name: [int(i) for i in raw[name]] for name in SPLIT_SIZES}
    seen: set[int] = set()
    for name, part in split.items():
        shared = seen & set(part)
        if shared:
            raise ValueError(f"photo ids in two parts of the split ({name}): {sorted(shared)[:5]}")
        seen |= set(part)
    return split


# --- captions ----------------------------------------------------------------------------


def slim_captions(ann_zip: Path) -> dict:
    """Build the course's caption file from COCO's annotations zip.

    Args:
        ann_zip: COCO's `annotations_trainval2017.zip` (it holds captions_val2017.json).

    Returns:
        {"attribution": str, "licence": "CC BY 4.0", "captions": {"139": [five strings], ...}};
        ids are strings, as JSON keys must be.

    Why this works: COCO lists five to seven captions per photo. Sorting by annotation id
    before keeping five makes "the first five" the same on every computer.
    """
    with zipfile.ZipFile(ann_zip) as archive:
        annotations = json.loads(archive.read(CAPTIONS_MEMBER))["annotations"]
    captions: dict[str, list[str]] = {}
    for a in sorted(annotations, key=lambda a: a["id"]):
        kept = captions.setdefault(str(a["image_id"]), [])
        if len(kept) < CAPTIONS_PER_PHOTO:
            kept.append(" ".join(a["caption"].split()))  # newlines and double spaces -> " "
    return {"attribution": COCO_ATTRIBUTION, "licence": "CC BY 4.0", "captions": captions}


def load_captions(path: Path) -> dict[int, list[str]]:
    """Read the course's caption file (the `coco-val2017-captions.json` release file).

    Args:
        path: A file in the format `slim_captions` returns.

    Returns:
        {image id: [five captions]}, ids as ints.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        int(i): [" ".join(c.split()) for c in caps[:CAPTIONS_PER_PHOTO]]
        for i, caps in raw["captions"].items()
    }


def training_pairs(
    split: dict[str, list[int]], captions: dict[int, list[str]]
) -> list[tuple[int, str]]:
    """Every (photo id, caption) pair in the training part: 4,000 x 5 = 20,000.

    Args:
        split: What `load_split` returned.
        captions: What `load_captions` returned.

    Returns:
        [(image id, caption), ...] for train photos only, in split order.
    """
    return [(i, c) for i in split["train"] for c in captions[i]]
