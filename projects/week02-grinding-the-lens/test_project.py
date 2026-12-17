"""Public tests for week 2. Run: uv run pytest projects/week02-grinding-the-lens"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from atelier.nbimport import load_exports, project_notebook

nb = load_exports(project_notebook(__file__))

# The shared example from the lectures: one image, one channel, one 2x2 kernel, no bias.
X = torch.tensor([[1.0, 2, 0], [0, 1, 3], [2, 1, 0]]).reshape(1, 1, 3, 3)
K = torch.tensor([[1.0, 0], [0, -1]]).reshape(1, 1, 2, 2)
ZERO_BIAS = torch.zeros(1)
Y = torch.tensor([[0.0, -1], [-1, 1]]).reshape(1, 1, 2, 2)
DELTA = torch.tensor([[1.0, 0], [0, 2]]).reshape(1, 1, 2, 2)


def random_case(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A random (2, 3, 7, 7) input, (4, 3, 3, 3) weight, and (4,) bias."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 3, 7, 7, generator=g)  # (B, C_in, H, W)
    w = torch.randn(4, 3, 3, 3, generator=g)  # (C_out, C_in, kH, kW)
    b = torch.randn(4, generator=g)  # (C_out,)
    return x, w, b


@pytest.mark.parametrize(
    ("n", "k", "padding", "stride", "expected"),
    [
        (5, 3, 1, 2, 3),
        (32, 3, 1, 1, 32),
        (28, 3, 0, 1, 26),
        (32, 5, 2, 2, 16),
        (7, 2, 0, 3, 2),
        (3, 2, 0, 1, 2),
        (6, 3, 1, 2, 3),
        (32, 2, 0, 2, 16),
    ],
)
def test_conv_output_size(n: int, k: int, padding: int, stride: int, expected: int) -> None:
    assert nb.conv_output_size(n, k, padding, stride) == expected


def test_loops_on_the_shared_example() -> None:
    assert torch.equal(nb.conv2d_loops(X, K, ZERO_BIAS), Y)


def test_im2col_conv_on_the_shared_example() -> None:
    assert torch.equal(nb.conv2d_im2col(X, K, ZERO_BIAS), Y)


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("padding", [0, 1])
def test_loops_match_conv2d(stride: int, padding: int) -> None:
    x, w, b = random_case()
    expected = F.conv2d(x, w, b, stride=stride, padding=padding)
    result = nb.conv2d_loops(x, w, b, stride=stride, padding=padding)
    assert result.shape == expected.shape
    assert torch.allclose(result, expected, atol=1e-5)


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("padding", [0, 1])
def test_im2col_matches_conv2d(stride: int, padding: int) -> None:
    x, w, b = random_case()
    expected = F.conv2d(x, w, b, stride=stride, padding=padding)
    result = nb.conv2d_im2col(x, w, b, stride=stride, padding=padding)
    assert result.shape == expected.shape
    assert torch.allclose(result, expected, atol=1e-5)


def test_im2col_shape() -> None:
    x, _, _ = random_case()
    # 7 + 2 - 3 = 6, 6 // 2 + 1 = 4 positions per side, so L = 16; 3 * 3 * 3 = 27 columns.
    assert nb.im2col(x, 3, 3, stride=2, padding=1).shape == (2, 16, 27)


def test_backward_on_the_shared_example() -> None:
    grad_x, grad_w, grad_b = nb.conv2d_backward(DELTA, X, K)
    assert torch.equal(grad_w, torch.tensor([[3.0, 8], [2, 1]]).reshape(1, 1, 2, 2))
    assert torch.equal(grad_b, torch.tensor([3.0]))
    expected_x = torch.tensor([[1.0, 0, 0], [0, 1, 0], [0, 0, -2]]).reshape(1, 1, 3, 3)
    assert torch.equal(grad_x, expected_x)


def test_conv2d_module_matches_nn_conv2d() -> None:
    torch.manual_seed(0)
    mine = nb.Conv2d(3, 8, 3, padding=1)
    library = nn.Conv2d(3, 8, 3, padding=1)
    assert mine.weight.shape == library.weight.shape
    assert mine.bias.shape == library.bias.shape
    count = sum(p.numel() for p in mine.parameters())
    assert count == sum(p.numel() for p in library.parameters())
    x = torch.randn(2, 3, 10, 10)
    with torch.no_grad():
        library.weight.copy_(mine.weight)
        library.bias.copy_(mine.bias)
        result, expected = mine(x), library(x)
    assert result.shape == expected.shape == (2, 8, 10, 10)
    assert torch.allclose(result, expected, atol=1e-5)


def test_lensnet_shape_and_parameters() -> None:
    torch.manual_seed(0)
    model = nb.LensNet()
    with torch.no_grad():
        assert model(torch.randn(4, 3, 32, 32)).shape == (4, 10)
    assert sum(p.numel() for p in model.parameters()) == 545_098


def test_cifar_dataset_items() -> None:
    g = torch.Generator().manual_seed(0)
    images = torch.randint(0, 256, (20, 3, 32, 32), dtype=torch.uint8, generator=g)
    labels = torch.arange(20) % 10
    mean, std = nb.channel_stats(images)
    assert mean.shape == std.shape == (3,)
    ds = nb.CifarDataset(images, labels, mean, std)
    assert len(ds) == 20
    x, y = ds[3]
    assert x.shape == (3, 32, 32) and x.dtype == torch.float32
    assert isinstance(y, int) and y == 3
    stacked = torch.stack([ds[i][0] for i in range(len(ds))])  # (20, 3, 32, 32)
    assert torch.allclose(stacked.mean(dim=(0, 2, 3)), torch.zeros(3), atol=1e-4)
    assert torch.allclose(stacked.std(dim=(0, 2, 3)), torch.ones(3), atol=1e-2)
