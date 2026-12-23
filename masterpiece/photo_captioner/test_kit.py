"""The kit's public checks for stage 2. Offline: nothing here downloads anything.

Copy this file and `tiny_clip_reference.pt` into your team repo's `checks/`, then run, from the
repo's top folder:

    uv run pytest checks/test_kit.py

The checks import your `captioner` package from `src/captioner`, found from the folder you run
in (or this file's folder) and the folders above it, or from the folder named by the
environment variable CAPTIONER_SRC (the folder that holds `captioner/`). Every check fails on
the untouched template, whose names raise NotImplementedError. The numbers are the stage 2
guide's hand examples (`photo_captioner/README.md`).
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
TINY = HERE / "tiny_clip_reference.pt"
TOLERANCE = 1e-4  # largest absolute gap allowed on the encoder's output


def find_src() -> Path | None:
    """The folder that holds your `captioner/` package, or None if there is none.

    Returns:
        CAPTIONER_SRC if set (or its parent, if it names the `captioner` folder itself);
        otherwise the first `src` holding `captioner/__init__.py` in the current folder, this
        file's folder, or any folder above either.
    """
    named = os.environ.get("CAPTIONER_SRC")
    if named:
        path = Path(named).resolve()
        return path.parent if path.name == "captioner" else path
    for start in (Path.cwd().resolve(), HERE):
        for folder in (start, *start.parents):
            if (folder / "src" / "captioner" / "__init__.py").is_file():
                return folder / "src"
    return None


def import_captioner(src: Path) -> ModuleType:
    """Import `captioner` from `src`, dropping any copy imported from somewhere else first."""
    for name in [m for m in sys.modules if m == "captioner" or m.startswith("captioner.")]:
        del sys.modules[name]
    sys.path.insert(0, str(src))
    return importlib.import_module("captioner")


SRC = find_src()
if SRC is None:
    pytest.skip(
        "no src/captioner package found here or above (set CAPTIONER_SRC to its folder)",
        allow_module_level=True,
    )
captioner = import_captioner(SRC)


# --- Lens ----------------------------------------------------------------------------------


def test_tiny_parity() -> None:
    # Random weights in OpenAI's names for a small ViT (width 64, 2 blocks, 4 heads, patch 8,
    # image 32, output 32), a fixed batch of 4 images, and what OpenAI's own code outputs.
    assert TINY.is_file(), f"copy tiny_clip_reference.pt next to this file ({HERE})"
    ref = torch.load(TINY, map_location="cpu", weights_only=True)
    model = captioner.build_clip_vit(ref["config"]).eval()
    captioner.load_clip_visual(model, ref["state_dict"])
    with torch.no_grad():
        out = model(ref["input"])  # (4, 3, 32, 32) -> (4, 32)
    assert out.shape == ref["output"].shape
    gap = (out - ref["output"]).abs().max().item()
    assert gap <= TOLERANCE, f"largest gap {gap:.3g} is above {TOLERANCE}"


def test_quickgelu_at_one() -> None:
    # sigmoid(1.702) = 1 / (1 + e^-1.702) = 1 / 1.1823 = 0.8458, times x = 1.
    value = captioner.QuickGELU()(torch.tensor(1.0)).item()
    assert round(value, 4) == 0.8458
    x = torch.linspace(-4, 4, 81)
    torch.testing.assert_close(captioner.QuickGELU()(x), x * torch.sigmoid(1.702 * x))


# --- Join ----------------------------------------------------------------------------------


def test_mapper_shape_and_count() -> None:
    mapper = captioner.Mapper(d_in=512, k=10, d_model=768)
    assert mapper(torch.randn(2, 512)).shape == (2, 10, 768)
    # One Linear 512 -> 7,680: 512 * 7,680 weights + 7,680 biases.
    assert sum(p.numel() for p in mapper.parameters()) == 3_939_840


def test_prefix_targets() -> None:
    # K = 3 prefix slots, two captions of 2 and 4 tokens, end token 19 in a 20-word vocabulary.
    k, eot = 3, 19
    prefix = torch.randn(2, k, 4)  # (B, K, C)
    emb = nn.Embedding(20, 4)
    inputs, targets = captioner.build_inputs_targets(prefix, [[1, 2], [3, 4, 5, 6]], emb, eot=eot)
    assert inputs.shape == (2, k + 4, 4)  # (B, K + T, C), T = the longest caption
    assert targets.shape == (2, k + 4)
    # The first K - 1 slots are ungraded; slot K - 1 predicts the first word; then each word
    # predicts the next, the last word predicts the end, and padding is -100.
    assert targets.tolist() == [
        [-100, -100, 1, 2, eot, -100, -100],
        [-100, -100, 3, 4, 5, 6, eot],
    ]
    torch.testing.assert_close(inputs[:, :k], prefix)  # the prefix comes first, unchanged
    torch.testing.assert_close(inputs[1, k:], emb(torch.tensor([3, 4, 5, 6])))


# --- Judge ---------------------------------------------------------------------------------

REFS = ["a cat sits on a mat", "the cat is on the mat"]
ONE = "a cat sits on the mat"
SHORT = "a cat on the mat"


def test_bleu4_one_caption() -> None:
    # p = 6/6, 5/5, 3/4, 1/3; BP = 1; (1 * 1 * 0.75 * 1/3) ** 0.25 = 0.7071.
    assert round(captioner.bleu4([ONE], [REFS]), 2) == 70.71


def test_bleu4_two_caption_corpus() -> None:
    # Counts add first: p = 11/11, 8/9, 4/7, 1/5; c = 11, r = 12; BP = e^(1 - 12/11).
    assert round(captioner.bleu4([ONE, SHORT], [REFS, REFS]), 2) == 51.55


def test_bleu4_zero_alone() -> None:
    # "a cat on the mat" alone has no matching 4-gram: p4 = 0/2, so its BLEU-4 is 0.
    assert captioner.bleu4([SHORT], [REFS]) == 0.0
