"""Your team's captioner package: every name the kit's tests and the grader import.

Each name below is a placeholder that raises NotImplementedError, so `checks/test_kit.py` fails
until you build it. Write each part in its own module (for example `clip_vit.py`, `mapper.py`,
`caption.py`, `bleu.py`, `train.py`), then replace its placeholder here with an import such as
`from captioner.mapper import Mapper`. Keep every name and signature: the tests call them as
written. Copy the kit's given `data.py` and `score.py` into this folder unchanged.
"""

from __future__ import annotations

from pathlib import Path

from torch import Tensor, nn

# The published ViT-B/32 image encoder's shape (Radford et al. 2021; OpenAI's clip/model.py).
CLIP_VIT_B32: dict = {
    "width": 768,  # C, each token's vector
    "heads": 12,
    "layers": 12,
    "patch": 32,  # P: 224 / 32 = 7, so 7 x 7 = 49 patches
    "image": 224,
    "output": 512,  # the image vector the mapper reads
}


def _todo(name: str) -> NotImplementedError:
    """The error every placeholder raises, naming what to build."""
    return NotImplementedError(f"{name} is not built yet: see photo_captioner/README.md")


# --- Lens: the image encoder and its weight loader ----------------------------------------


class QuickGELU(nn.Module):
    """CLIP's activation, x · sigmoid(1.702 x). Replace with your own."""

    def forward(self, x: Tensor) -> Tensor:
        """Apply QuickGELU to every entry of x (any shape)."""
        raise _todo("QuickGELU")


def build_clip_vit(cfg: dict) -> nn.Module:
    """Build your week 14 ViT grown to CLIP's encoder: (B, 3, image, image) -> (B, output)."""
    raise _todo("build_clip_vit")


def load_clip_visual(model: nn.Module, state_dict: dict[str, Tensor]) -> None:
    """Copy OpenAI's CLIP image-encoder weights (OpenAI's names) into your model, in place."""
    raise _todo("load_clip_visual")


# --- Join: the mapper, the prefix join, the captioner, training ---------------------------


class Mapper(nn.Module):
    """One image vector (B, d_in) -> K prefix vectors (B, K, d_model). Replace with your own."""

    def __init__(self, d_in: int = 512, k: int = 10, d_model: int = 768) -> None:
        super().__init__()
        raise _todo("Mapper")


def build_inputs_targets(
    prefix: Tensor,
    token_ids: list[list[int]],
    tok_emb: nn.Embedding,
    eot: int = 50256,
    max_tokens: int = 30,
) -> tuple[Tensor, Tensor]:
    """Prefix (B, K, C) + captions -> inputs (B, K+T, C) and targets (B, K+T), −100 where skipped."""
    raise _todo("build_inputs_targets")


class Captioner(nn.Module):
    """The mapper and GPT-2 with LoRA, joined. Replace with your own."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__()
        raise _todo("Captioner")


def first_batch_ids(
    cfg: dict, split: dict[str, list[int]], captions: dict[int, list[str]]
) -> list[int]:
    """The photo ids of the first batch your training loader draws (one per pair)."""
    raise _todo("first_batch_ids")


def save_captioner(model: Captioner, path: Path) -> None:
    """Save the LoRA pairs and the mapper (not GPT-2's own weights) to `path`."""
    raise _todo("save_captioner")


def load_captioner(path: Path) -> Captioner:
    """Rebuild a Captioner from a file `save_captioner` wrote."""
    raise _todo("load_captioner")


def caption(model: Captioner, vectors: Tensor, max_tokens: int = 30) -> list[str]:
    """One caption per raw CLIP vector (N, 512), written greedily."""
    raise _todo("caption")


# --- Judge: BLEU-4 by hand ----------------------------------------------------------------


def bleu4(hypotheses: list[str], references: list[list[str]]) -> float:
    """Corpus BLEU-4, 0–100, by hand (no nltk, no score.py)."""
    raise _todo("bleu4")


__all__ = [
    "CLIP_VIT_B32",
    "Captioner",
    "Mapper",
    "QuickGELU",
    "bleu4",
    "build_clip_vit",
    "build_inputs_targets",
    "caption",
    "first_batch_ids",
    "load_captioner",
    "load_clip_visual",
    "save_captioner",
]
