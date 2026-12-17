"""Public tests for week 3. Run: uv run pytest projects/week03-gear-trains"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18

from atelier.nbimport import load_exports, project_notebook

nb = load_exports(project_notebook(__file__))

# The lecture example: one channel, a batch of four single pixels, x = [1, 1, 3, 3].
X = torch.tensor([1.0, 1, 3, 3]).reshape(4, 1, 1, 1)  # (B, C, H, W)
GAMMA = torch.tensor([2.0])
BETA = torch.tensor([0.5])


def reference_crop(x: torch.Tensor, padding: int, g: torch.Generator) -> torch.Tensor:
    """Pad with zeros, draw (top, left) per image in one call, and cut each window."""
    _, _, h, w = x.shape
    offsets = torch.randint(0, 2 * padding + 1, (x.shape[0], 2), generator=g)  # (B, 2)
    padded = F.pad(x, (padding, padding, padding, padding))  # (B, C, H + 2p, W + 2p)
    windows = [
        padded[i, :, top : top + h, left : left + w]
        for i, (top, left) in enumerate(offsets.tolist())
    ]
    return torch.stack(windows)  # (B, C, H, W)


def reference_flip(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """One coin per image: flip left-right where the draw is below 0.5."""
    flip = torch.rand(x.shape[0], generator=g) < 0.5  # (B,)
    return torch.where(flip[:, None, None, None], x.flip(3), x)


def random_images(n: int, size: int = 8, seed: int = 0) -> torch.Tensor:
    """Random uint8 images, (n, 3, size, size)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n, 3, size, size), dtype=torch.uint8, generator=g)


def frozen_resnet18() -> nn.Module:
    """An untrained ResNet-18 with its classifier removed, so it outputs 512 features."""
    torch.manual_seed(0)
    backbone = resnet18(weights=None)  # no download
    backbone.fc = nn.Identity()
    return backbone


def test_batch_norm_on_deck_01_example() -> None:
    y, new_mean, new_var = nb.batch_norm(
        X, GAMMA, BETA, torch.zeros(1), torch.ones(1), training=True, momentum=0.1
    )
    expected = torch.tensor([-1.5, -1.5, 2.5, 2.5]).reshape(4, 1, 1, 1)
    assert y.shape == X.shape
    assert torch.allclose(y, expected, atol=1e-4)  # eps makes -1.5 into -1.49999
    assert torch.allclose(new_mean, torch.tensor([0.2]), atol=1e-4)
    assert torch.allclose(new_var, torch.tensor([1.0333]), atol=1e-4)  # unbiased 4/3
    y_eval, _, _ = nb.batch_norm(
        torch.tensor([3.0]).reshape(1, 1, 1, 1), GAMMA, BETA, new_mean, new_var, training=False
    )
    assert torch.allclose(y_eval, torch.tensor([6.0089]).reshape(1, 1, 1, 1), atol=1e-4)


def test_one_value_per_channel_raises_in_training() -> None:
    x = torch.tensor([1.0, 2.0]).reshape(1, 2, 1, 1)  # B = H = W = 1
    gamma, beta = torch.ones(2), torch.zeros(2)
    with pytest.raises(ValueError, match="more than 1 value per channel"):
        nb.batch_norm(x, gamma, beta, torch.zeros(2), torch.ones(2), training=True)
    y, _, _ = nb.batch_norm(x, gamma, beta, torch.zeros(2), torch.ones(2), training=False)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_batchnorm2d_matches_nn_batchnorm2d() -> None:
    g = torch.Generator().manual_seed(1)
    mine = nb.BatchNorm2d(3)
    with torch.no_grad():
        mine.weight.copy_(torch.randn(3, generator=g))
        mine.bias.copy_(torch.randn(3, generator=g))
        mine.running_mean.copy_(torch.randn(3, generator=g))
        mine.running_var.copy_(torch.rand(3, generator=g) + 0.5)
    library = nn.BatchNorm2d(3)
    library.load_state_dict(mine.state_dict(), strict=True)
    mine.load_state_dict(library.state_dict(), strict=True)  # the names match both ways

    x = torch.randn(4, 3, 5, 5, generator=g)  # (B, C, H, W)
    mine.train()
    library.train()
    result, expected = mine(x), library(x)
    assert result.shape == expected.shape
    assert torch.allclose(result, expected, atol=1e-5)
    assert torch.allclose(mine.running_mean, library.running_mean, atol=1e-6)
    assert torch.allclose(mine.running_var, library.running_var, atol=1e-6)
    assert mine.num_batches_tracked.dtype == torch.long
    assert int(mine.num_batches_tracked) == int(library.num_batches_tracked) == 1

    mine.eval()
    library.eval()
    with torch.no_grad():
        assert torch.allclose(mine(x), library(x), atol=1e-5)


def test_residual_block_shapes() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 16, 8, 8)  # (B, C, H, W)
    same = nb.ResidualBlock(16, 16, 1)
    assert isinstance(same.shortcut, nn.Identity)
    assert same(x).shape == (2, 16, 8, 8)
    down = nb.ResidualBlock(16, 32, 2)
    assert down(x).shape == (2, 32, 4, 4)
    # A 1x1 convolution (16 * 32 = 512 weights) plus a BatchNorm (32 weights, 32 biases).
    assert sum(p.numel() for p in down.shortcut.parameters()) == 576


def test_resnet8_shape_and_parameters() -> None:
    torch.manual_seed(0)
    model = nb.ResNet8()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10)
    assert sum(p.numel() for p in model.parameters()) == 78_042
    parts = [model.stem, model.layer1, model.layer2, model.layer3, model.fc]
    counts = [sum(p.numel() for p in part.parameters()) for part in parts]
    assert counts == [464, 4_672, 14_528, 57_728, 650]


def test_random_crop_matches_reference() -> None:
    x = random_images(6)
    result = nb.random_crop(x, 2, torch.Generator().manual_seed(1851))
    expected = reference_crop(x, 2, torch.Generator().manual_seed(1851))
    assert result.shape == x.shape
    assert result.dtype == torch.uint8
    assert torch.equal(result, expected)


def test_random_flip_matches_reference() -> None:
    x = random_images(16)
    result = nb.random_flip(x, torch.Generator().manual_seed(1851))
    expected = reference_flip(x, torch.Generator().manual_seed(1851))
    assert result.shape == x.shape
    assert result.dtype == torch.uint8
    assert torch.equal(result, expected)


def test_crop_without_padding_is_identity() -> None:
    x = random_images(5)
    assert torch.equal(nb.random_crop(x, 0, torch.Generator().manual_seed(1851)), x)


def test_extract_features_shape() -> None:
    x = random_images(5, size=64)
    features = nb.extract_features(frozen_resnet18(), x)
    assert features.shape == (5, 512)


def test_extract_features_uneven_batches() -> None:
    x = random_images(7, size=64, seed=1)
    in_threes = nb.extract_features(frozen_resnet18(), x, batch_size=3)  # 3 + 3 + 1
    all_at_once = nb.extract_features(frozen_resnet18(), x, batch_size=7)
    assert in_threes.shape == (7, 512)
    assert torch.allclose(in_threes, all_at_once, atol=1e-4)


def test_train_head_returns_linear() -> None:
    g = torch.Generator().manual_seed(2)
    centers = torch.cat([torch.ones(20, 512), -torch.ones(20, 512)])  # two clusters
    features = centers + 0.1 * torch.randn(40, 512, generator=g)
    labels = torch.cat([torch.zeros(20), torch.ones(20)]).long()
    head = nb.train_head(features, labels, epochs=50, lr=0.01)
    assert isinstance(head, nn.Linear)
    assert head.in_features == 512 and head.out_features == 10
    with torch.no_grad():
        accuracy = (head(features).argmax(dim=1) == labels).float().mean().item()
    assert accuracy == 1.0


# Part G: deck 03's hand examples. Boxes A, B, C, D and their scores for NMS.
DECK_BOXES = torch.tensor([[0.0, 0, 4, 4], [1, 0, 5, 4], [6, 1, 9, 4], [6, 0, 9, 4]])
DECK_SCORES = torch.tensor([0.9, 0.8, 0.7, 0.6])


def test_pixel_argmax_on_deck_03_example() -> None:
    scores = torch.tensor(
        [
            [[2.0, 0.1], [0.5, 1.0]],  # background
            [[0.3, 1.5], [0.2, 0.4]],  # dog
            [[0.1, 0.2], [1.8, 0.9]],  # bicycle
        ]
    ).unsqueeze(0)  # (B, K, H, W) = (1, 3, 2, 2)
    mask = nb.pixel_argmax(scores)
    assert mask.dtype == torch.long
    assert torch.equal(mask, torch.tensor([[[0, 1], [2, 0]]]))


def test_box_from_mask_on_deck_03_example() -> None:
    mask = torch.tensor([[0, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 0]])
    box = nb.box_from_mask(mask)
    assert box.dtype == torch.float32
    # x first, and x2, y2 are the last pixel's index (not its edge), as in masks_to_boxes.
    assert torch.equal(box, torch.tensor([1.0, 1, 3, 2]))


def test_iou_on_deck_03_example() -> None:
    table = nb.iou(DECK_BOXES, DECK_BOXES)
    expected = torch.tensor([[1, 0.6, 0, 0], [0.6, 1, 0, 0], [0, 0, 1, 0.75], [0, 0, 0.75, 1]])
    assert table.shape == (4, 4)
    assert torch.allclose(table, expected, atol=1e-6)  # A-B 12/20, C-D 9/12
    assert nb.iou(DECK_BOXES[:1], DECK_BOXES[1:]).shape == (1, 3)  # (N, M), not square


def test_iou_of_boxes_that_miss_is_zero() -> None:
    # A and C miss in both x and y here, so an unclamped width and height are both negative.
    a = torch.tensor([[0.0, 0, 4, 4]])
    c = torch.tensor([[6.0, 6, 9, 9]])
    touching = torch.tensor([[4.0, 0, 8, 4]])  # shares only A's right edge
    assert nb.iou(a, c).item() == 0
    assert nb.iou(a, touching).item() == 0


def test_nms_on_deck_03_example() -> None:
    kept = nb.nms(DECK_BOXES, DECK_SCORES, 0.5)
    assert kept.dtype == torch.long
    assert kept.tolist() == [0, 2]  # keep A, drop B (0.6); keep C, drop D (0.75)
    # Out of score order, the indices still name the original boxes.
    assert nb.nms(DECK_BOXES, torch.tensor([0.6, 0.7, 0.8, 0.9]), 0.5).tolist() == [3, 1]


def test_nms_single_box_and_tied_scores() -> None:
    assert nb.nms(DECK_BOXES[:1], DECK_SCORES[:1], 0.5).tolist() == [0]
    same = DECK_BOXES[[0, 0]]  # the same box twice, the same score: the lower index is kept
    assert nb.nms(same, torch.tensor([0.5, 0.5]), 0.5).tolist() == [0]
