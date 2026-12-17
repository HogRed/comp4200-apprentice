"""Public tests for week 7. Run: uv run pytest projects/week07-attention-part-one"""

import pytest
import torch
import torch.nn.functional as F

from atelier.nbimport import load_exports, project_notebook

nb = load_exports(project_notebook(__file__))

# Deck 01's running example: three tokens of width 2.
X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # (T, C)
S = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 2.0]])  # X Xᵀ, (T, T)
A = torch.tensor(
    [[0.4223, 0.1554, 0.4223], [0.1554, 0.4223, 0.4223], [0.2119, 0.2119, 0.5761]]
)  # (T, T)
Z = torch.tensor([[0.8446, 0.5777], [0.5777, 0.8446], [0.7881, 0.7881]])  # (T, C)

# Deck 02's weights in the row-vector convention (Q = X W_q), and what they give.
W_Q = torch.tensor([[1.0, 1.0], [0.0, 1.0]])  # (C, D)
W_K = torch.eye(2)
W_V = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
Q = torch.tensor([[1.0, 1.0], [0.0, 1.0], [1.0, 2.0]])  # (T, D)
K = X.clone()
V = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 2.0]])
WEIGHTS = torch.tensor(
    [[0.2483, 0.2483, 0.5035], [0.1978, 0.4011, 0.4011], [0.1400, 0.2840, 0.5760]]
)  # (T, T_k)
OUT = torch.tensor([[0.7517, 1.5035], [0.5989, 1.6044], [0.7160, 1.7199]])  # (T, D)

DECK = 1e-4  # against the decks' 4-decimal values
TORCH = 1e-6  # against PyTorch's own functions


def test_softmax_rows_deck01() -> None:
    assert torch.allclose(nb.softmax_rows(S), A, atol=DECK)


def test_softmax_rows_sums_to_one_any_shape() -> None:
    scores = torch.randn(2, 3, 5, generator=torch.Generator().manual_seed(1851))
    weights = nb.softmax_rows(scores)
    assert weights.shape == (2, 3, 5)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 3), atol=TORCH)
    assert torch.allclose(weights, torch.softmax(scores, dim=-1), atol=TORCH)


def test_simple_self_attention_deck01() -> None:
    context, weights = nb.simple_self_attention(X)
    assert context.shape == (3, 2) and weights.shape == (3, 3)
    assert torch.allclose(context, Z, atol=DECK)
    assert torch.allclose(weights, A, atol=DECK)


def test_scaled_attention_deck02() -> None:
    assert torch.equal(X @ W_Q, Q) and torch.equal(X @ W_K, K) and torch.equal(X @ W_V, V)
    out, weights = nb.scaled_dot_product_attention(Q, K, V)
    assert out.shape == (3, 2) and weights.shape == (3, 3)
    assert torch.allclose(out, OUT, atol=DECK)
    assert torch.allclose(weights, WEIGHTS, atol=DECK)


def test_scaled_attention_matches_torch() -> None:
    g = torch.Generator().manual_seed(1851)
    q, k, v = (torch.randn(4, 7, 16, generator=g) for _ in range(3))  # (B, T, D)
    out, weights = nb.scaled_dot_product_attention(q, k, v)
    assert out.shape == (4, 7, 16) and weights.shape == (4, 7, 7)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v), atol=TORCH)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(4, 7), atol=TORCH)


def test_scaled_attention_rejects_mismatch() -> None:
    q = torch.randn(3, 4)
    k = torch.randn(3, 3)
    v = torch.randn(3, 2)
    with pytest.raises(ValueError):
        nb.scaled_dot_product_attention(q, k, v)


def test_self_attention_shapes() -> None:
    torch.manual_seed(1851)
    module = nb.SelfAttention(3, 2)
    out = module(torch.randn(2, 5, 3))  # (B, T, C)
    assert out.shape == (2, 5, 2)  # (B, T, D)
    assert module.attn_weights.shape == (2, 5, 5)
    assert torch.allclose(module.attn_weights.sum(dim=-1), torch.ones(2, 5), atol=TORCH)


def test_self_attention_rejects_bad_input() -> None:
    module = nb.SelfAttention(3, 2)
    with pytest.raises(ValueError):
        module(torch.randn(5, 3))  # no batch axis
    with pytest.raises(ValueError):
        module(torch.randn(2, 5, 4))  # width 4, module expects 3


def test_self_attention_linear_layout() -> None:
    module = nb.SelfAttention(3, 2)
    for layer in (module.W_query, module.W_key, module.W_value):
        assert layer.weight.shape == (2, 3)  # nn.Linear stores (D, C)
        assert layer.bias is None
    module = nb.SelfAttention(2, 2)
    with torch.no_grad():
        module.W_query.weight.copy_(torch.tensor([[1.0, 0.0], [1.0, 1.0]]))  # W_q transposed
        module.W_key.weight.copy_(torch.eye(2))
        module.W_value.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 2.0]]))
    out = module(X.unsqueeze(0))  # (1, T, C)
    assert out.shape == (1, 3, 2)
    assert torch.allclose(out[0], OUT, atol=DECK)
    assert torch.allclose(module.attn_weights[0], WEIGHTS, atol=DECK)
