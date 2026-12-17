"""Checks for the toy captioner. Run: uv run pytest masterpiece/toy_captioner"""

import importlib.util
from pathlib import Path
from types import ModuleType

import torch


def load_toy() -> ModuleType:
    """Load toy_captioner.py from this folder (a bare import fails under --import-mode=importlib)."""
    path = Path(__file__).with_name("toy_captioner.py")
    spec = importlib.util.spec_from_file_location("toy_captioner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


toy = load_toy()


def colour_of(region: torch.Tensor) -> str:
    """Name the pure colour that fills most of a (3, H, W) region's lit pixels."""
    lit = region.sum(dim=(1, 2))  # (3,): how much of each channel is switched on
    return ("red", "green", "blue")[int(lit.argmax())]


def shape_of(region: torch.Tensor) -> str:
    """Name the one shape in a (3, H, W) region by its area in lit pixels.

    A circle of radius 5 covers 80 pixels, a 10-by-10 square 100, and a triangle with base 10
    and height 10 covers 50, so the area alone tells them apart.
    """
    area = int((region.sum(dim=0) > 0).sum())
    if area < 70:
        return "triangle"
    return "circle" if area < 90 else "square"


def decode(row: torch.Tensor) -> list[str]:
    """Turn one row of token ids into its words, dropping <pad>, <start> and <end>."""
    words = [toy.VOCAB[i] for i in row.tolist()]
    return [w for w in words if w not in ("<pad>", "<start>", "<end>")]


def test_dataset_shapes_and_rule() -> None:
    """Images and tokens have the right shapes, and every caption is true of its image."""
    images, tokens = toy.make_dataset(40, seed=0)
    assert images.shape == (40, 3, 32, 32)
    assert images.dtype == torch.float32
    assert images.min() >= 0.0 and images.max() <= 1.0
    assert tokens.shape == (40, toy.MAX_LEN)
    assert tokens.dtype == torch.long
    assert len(toy.VOCAB) == 12 and toy.VOCAB[:3] == ["<pad>", "<start>", "<end>"]

    seen_lengths = set()
    for image, row in zip(images, tokens):
        words = decode(row)
        ids = row.tolist()
        # Padding fills the tail, after the <end> token.
        end = ids.index(toy.VOCAB.index("<end>"))
        assert all(i == 0 for i in ids[end + 1 :])
        assert 0 not in ids[: end + 1]
        if len(words) == 3:
            # "a red circle": the one shape's colour is the image's only colour.
            assert words[0] == "a"
            assert words[1] == colour_of(image)
            assert words[2] == shape_of(image)
        else:
            # "a red circle left of a blue square": left half holds the first shape.
            assert len(words) == 8
            assert words[0] == "a" and words[3:6] == ["left", "of", "a"]
            assert words[1] == colour_of(image[:, :, :16])
            assert words[6] == colour_of(image[:, :, 16:])
            assert words[2] == shape_of(image[:, :, :16])
            assert words[7] == shape_of(image[:, :, 16:])
        seen_lengths.add(len(words))
    assert seen_lengths == {3, 8}


def test_training_lowers_loss() -> None:
    """The second epoch's mean loss is lower than the first's."""
    torch.manual_seed(0)
    images, tokens = toy.make_dataset(256, seed=0)
    model = toy.build_model()
    losses = toy.train(model, images, tokens, epochs=2)
    assert len(losses) == 2
    assert losses[1] < losses[0]


def test_caption_plain_words() -> None:
    """A caption is plain words: no special tokens, at most MAX_LEN - 1 of them (no <start>)."""
    torch.manual_seed(0)
    images, _ = toy.make_dataset(4, seed=1)
    model = toy.build_model()
    for image in images:
        text = toy.caption(model, image)
        assert isinstance(text, str)
        words = text.split()
        assert len(words) <= toy.MAX_LEN - 1
        assert not {"<pad>", "<start>", "<end>"} & set(words)
