"""Public tests for week 1. Run: uv run pytest projects/week01-entering-the-atelier"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from atelier.nbimport import load_exports, project_notebook

nb = load_exports(project_notebook(__file__))

N_IN, N_HIDDEN, N_OUT = 784, 32, 10
NAMES = ("W1", "b1", "W2", "b2")


def make_batch(b: int = 8, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """A synthetic batch: random pixels, random labels, freshly initialized parameters."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(b, N_IN, generator=g)  # (B, 784) pixels in [0, 1]
    y = torch.randint(0, N_OUT, (b,), generator=g)  # (B,) class labels
    params = nb.init_params(N_IN, N_HIDDEN, N_OUT, torch.Generator().manual_seed(seed))
    return x, y, params


def autograd_gradients(x: torch.Tensor, y: torch.Tensor, params: dict) -> dict:
    """Reference gradients from PyTorch's own loss and autograd."""
    leaves = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
    logits, _ = nb.forward(x, leaves)
    F.cross_entropy(logits, y).backward()
    return {k: v.grad for k, v in leaves.items()}


def test_init_params_shapes() -> None:
    _, _, p = make_batch()
    assert p["W1"].shape == (N_IN, N_HIDDEN) and p["b1"].shape == (N_HIDDEN,)
    assert p["W2"].shape == (N_HIDDEN, N_OUT) and p["b2"].shape == (N_OUT,)


def test_forward_returns_logits_per_example() -> None:
    x, _, p = make_batch()
    logits, _ = nb.forward(x, p)
    assert logits.shape == (8, N_OUT)


def test_cross_entropy_matches_pytorch() -> None:
    x, y, p = make_batch()
    logits, _ = nb.forward(x, p)
    assert torch.allclose(nb.cross_entropy(logits, y), F.cross_entropy(logits, y), atol=1e-6)


def test_hand_gradients_match_autograd() -> None:
    x, y, p = make_batch()
    expected = autograd_gradients(x, y, p)
    with torch.no_grad():
        logits, cache = nb.forward(x, p)
        grads = nb.backward(logits, y, cache, p)
    for name in NAMES:
        assert grads[name].shape == p[name].shape, name
        assert torch.allclose(grads[name], expected[name], atol=1e-6, rtol=1e-4), name


def test_check_gradients_reports_small_differences() -> None:
    x, y, p = make_batch()
    diffs = nb.check_gradients(x, y, p)
    assert set(diffs) == set(NAMES)
    assert max(diffs.values()) < 1e-5


def test_digit_dataset_items() -> None:
    images = torch.randint(0, 256, (5, 28, 28), dtype=torch.uint8)
    labels = torch.tensor([3, 1, 4, 1, 5])
    ds = nb.DigitDataset(images, labels)
    assert len(ds) == 5
    x, y = ds[2]
    assert x.shape == (784,) and x.dtype == torch.float32
    assert torch.allclose(x, images[2].flatten().float() / 255)
    assert int(y) == 4


def test_two_layer_net_shapes_and_names() -> None:
    model = nb.TwoLayerNet(N_IN, N_HIDDEN, N_OUT)
    assert model(torch.rand(4, N_IN)).shape == (4, N_OUT)
    expected = {"hidden.weight", "hidden.bias", "output.weight", "output.bias"}
    assert set(model.state_dict()) == expected


def tiny_loader() -> DataLoader:
    g = torch.Generator().manual_seed(1)
    x = torch.rand(64, N_IN, generator=g)  # (64, 784)
    y = torch.randint(0, N_OUT, (64,), generator=g)  # (64,)
    return DataLoader(TensorDataset(x, y), batch_size=16)


def test_train_lowers_the_loss() -> None:
    torch.manual_seed(0)
    model = nb.TwoLayerNet(N_IN, N_HIDDEN, N_OUT)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    losses = nb.train(model, tiny_loader(), optimizer, epochs=20)
    assert len(losses) == 20 * 4  # one loss per batch: 64 examples / 16 per batch
    assert sum(losses[-4:]) < sum(losses[:4])


def test_evaluate_returns_accuracy() -> None:
    accuracy = nb.evaluate(nb.TwoLayerNet(N_IN, N_HIDDEN, N_OUT), tiny_loader())
    assert isinstance(accuracy, float), (
        f"evaluate should return a Python float (use .item()), got {type(accuracy).__name__}"
    )
    assert 0.0 <= accuracy <= 1.0
