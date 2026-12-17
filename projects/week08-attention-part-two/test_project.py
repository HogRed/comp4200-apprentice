"""Public tests for week 8. Run: uv run pytest projects/week08-attention-part-two"""

import pytest
import torch
import torch.nn.functional as F

from atelier.nbimport import load_exports, project_notebook

nb = load_exports(project_notebook(__file__))

# Deck 01's running example (week 7 deck 02's): three tokens of width 2.
X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # (T, C)
Q = torch.tensor([[1.0, 1.0], [0.0, 1.0], [1.0, 2.0]])  # (T, D), X W_q
K = X.clone()  # X W_k, W_k = I
V = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 2.0]])  # X W_v
LINEAR_WEIGHTS = {  # nn.Linear layout (D, C): W_q transposed, W_k and W_v unchanged
    "W_query": torch.tensor([[1.0, 0.0], [1.0, 1.0]]),
    "W_key": torch.eye(2),
    "W_value": torch.tensor([[1.0, 0.0], [0.0, 2.0]]),
}
LAYERS = ("W_query", "W_key", "W_value")
MASK = torch.tensor([[False, True, True], [False, False, True], [False, False, False]])
A = torch.tensor([[1.0, 0.0, 0.0], [0.3302, 0.6698, 0.0], [0.1400, 0.2840, 0.5760]])  # (T, T)
Z = torch.tensor([[1.0, 0.0], [0.3302, 1.3395], [0.7160, 1.7199]])  # (T, D)

# Deck 03's two heads of width 1, and their outputs side by side.
HEAD_WEIGHTS = (  # (W_query, W_key, W_value) weights of one head, each (1, C)
    (torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])),
    (torch.tensor([[1.0, 1.0]]), torch.tensor([[0.0, 1.0]]), torch.tensor([[0.0, 2.0]])),
)
HEAD_A = (
    torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.4223, 0.1554, 0.4223]]),
    torch.tensor([[1.0, 0.0, 0.0], [0.2689, 0.7311, 0.0], [0.0634, 0.4683, 0.4683]]),
)
Z_HEADS = torch.tensor([[1.0, 0.0], [0.5, 1.4621], [0.8446, 1.8732]])  # (T, H · D_h)

DECK = 1e-4  # against the decks' 4-decimal values
TORCH = 1e-6  # against PyTorch's own functions


def generator() -> torch.Generator:
    return torch.Generator().manual_seed(1851)


def load_layers(module: torch.nn.Module, weights: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name in LAYERS:
            getattr(module, name).weight.copy_(weights[name])


def test_causal_mask_small() -> None:
    mask = nb.causal_mask(3)
    assert mask.dtype == torch.bool
    assert torch.equal(mask, MASK)


def test_masked_softmax_small() -> None:
    scores = torch.tensor([0.0, 0.7071, 0.7071])  # deck 01's row 1
    weights = nb.masked_softmax(scores, torch.tensor([False, False, True]))
    assert torch.allclose(weights, torch.tensor([0.3302, 0.6698, 0.0]), atol=DECK)
    assert weights[2] == 0


def test_causal_attention_deck01() -> None:
    out, weights = nb.causal_attention(Q, K, V)
    assert out.shape == (3, 2) and weights.shape == (3, 3)
    assert torch.allclose(weights, A, atol=DECK)
    assert torch.allclose(out, Z, atol=DECK)


def test_causal_attention_matches_torch() -> None:
    g = generator()
    q, k, v = (torch.randn(4, 7, 16, generator=g) for _ in range(3))  # (B, T, D)
    out, weights = nb.causal_attention(q, k, v)
    assert out.shape == (4, 7, 16) and weights.shape == (4, 7, 7)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(out, expected, atol=TORCH)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(4, 7), atol=TORCH)
    assert torch.equal(torch.triu(weights, diagonal=1), torch.zeros(4, 7, 7))


def test_causal_attention_rejects_mismatch() -> None:
    with pytest.raises(ValueError):
        nb.causal_attention(torch.randn(3, 4), torch.randn(3, 3), torch.randn(3, 2))  # widths
    with pytest.raises(ValueError):
        nb.causal_attention(torch.randn(3, 4), torch.randn(5, 4), torch.randn(5, 2))  # lengths
    with pytest.raises(ValueError):
        nb.causal_attention(torch.randn(4), torch.randn(3, 4), torch.randn(3, 2))  # no T axis


def test_dropout_eval_and_zero() -> None:
    x = torch.randn(4, 5, generator=generator())
    assert torch.equal(nb.dropout(x, 0.5, training=False), x)
    assert torch.equal(nb.dropout(x, 0.0, training=True), x)


@pytest.mark.parametrize("p", [0.1, 0.25])
def test_dropout_scales_survivors(p: float) -> None:
    # p = 0.5 would hide a 1/p scale, because 1/p = 1/(1 - p) there.
    x = torch.rand(100_000, generator=generator()) + 0.5  # every entry nonzero
    out = nb.dropout(x, p, training=True, generator=torch.Generator().manual_seed(1852))
    assert out.shape == x.shape and out.dtype == x.dtype
    kept = out != 0
    assert torch.allclose(out[kept], x[kept] / (1 - p), atol=TORCH)
    assert abs(kept.float().mean().item() - (1 - p)) < 0.01


def test_dropout_rejects_bad_p() -> None:
    x = torch.ones(3)
    for p in (1.0, -0.1):
        for training in (True, False):
            with pytest.raises(ValueError):
                nb.dropout(x, p, training=training)


def test_causal_attention_module_shapes() -> None:
    torch.manual_seed(1851)
    module = nb.CausalAttention(3, 2, 8, 0.0)
    assert module.mask.shape == (8, 8)
    out = module(torch.randn(2, 5, 3, generator=generator()))  # (B, T, C)
    assert out.shape == (2, 5, 2)  # (B, T, D)
    assert module.attn_weights.shape == (2, 5, 5)
    assert torch.allclose(module.attn_weights.sum(dim=-1), torch.ones(2, 5), atol=TORCH)
    assert torch.equal(torch.triu(module.attn_weights, diagonal=1), torch.zeros(2, 5, 5))
    module = nb.CausalAttention(2, 2, 3, 0.0)
    load_layers(module, LINEAR_WEIGHTS)
    out = module(X.unsqueeze(0))  # deck 01's numbers
    assert torch.allclose(out[0], Z, atol=DECK)
    assert torch.allclose(module.attn_weights[0], A, atol=DECK)


def test_causal_attention_module_rejects_bad_input() -> None:
    module = nb.CausalAttention(3, 2, 4, 0.0)
    with pytest.raises(ValueError):
        module(torch.randn(5, 3))  # no batch axis
    with pytest.raises(ValueError):
        module(torch.randn(2, 4, 5))  # width 5, module expects 3
    with pytest.raises(ValueError):
        module(torch.randn(2, 5, 3))  # 5 positions, context_length 4


def test_wrapper_concatenates() -> None:
    torch.manual_seed(1851)
    wrapper = nb.MultiHeadAttentionWrapper(3, 2, 6, 0.0, 3)
    assert len(wrapper.heads) == 3
    x = torch.randn(2, 5, 3, generator=generator())
    out = wrapper(x)
    assert out.shape == (2, 5, 6)  # (B, T, num_heads · d_out)
    for h, head in enumerate(wrapper.heads):
        assert torch.allclose(out[..., 2 * h : 2 * h + 2], head(x), atol=TORCH)


def test_mha_shapes_and_weights() -> None:
    torch.manual_seed(1851)
    module = nb.MultiHeadAttention(4, 4, 6, 0.0, 2)
    assert module.head_dim == 2 and module.out_proj.weight.shape == (4, 4)
    out = module(torch.randn(2, 5, 4, generator=generator()))
    assert out.shape == (2, 5, 4)
    assert module.attn_weights.shape == (2, 2, 5, 5)  # (B, H, T, T)
    assert torch.allclose(module.attn_weights.sum(dim=-1), torch.ones(2, 2, 5), atol=TORCH)
    assert torch.equal(torch.triu(module.attn_weights, diagonal=1), torch.zeros(2, 2, 5, 5))
    with pytest.raises(ValueError):
        nb.MultiHeadAttention(4, 6, 6, 0.0, 4)  # 6 does not split into 4 heads


def test_copy_heads_matches_wrapper() -> None:
    # Deck 03 by hand: two heads of width 1 on deck 01's tokens.
    wrapper = nb.MultiHeadAttentionWrapper(2, 1, 3, 0.0, 2)
    with torch.no_grad():
        for head, weights in zip(wrapper.heads, HEAD_WEIGHTS):
            for name, weight in zip(LAYERS, weights):
                getattr(head, name).weight.copy_(weight)
    out = wrapper(X.unsqueeze(0))
    assert torch.allclose(out[0], Z_HEADS, atol=DECK)
    for head, expected in zip(wrapper.heads, HEAD_A):
        assert torch.allclose(head.attn_weights[0], expected, atol=DECK)
    mha = nb.MultiHeadAttention(2, 2, 3, 0.0, 2)
    nb.copy_heads_into(wrapper, mha)
    assert torch.equal(mha.W_query.weight, LINEAR_WEIGHTS["W_query"])  # the heads, stacked
    assert torch.allclose(mha(X.unsqueeze(0))[0], Z_HEADS, atol=DECK)
    # Random weights, three heads of width 2.
    torch.manual_seed(1851)
    wrapper = nb.MultiHeadAttentionWrapper(5, 2, 7, 0.0, 3)
    mha = nb.MultiHeadAttention(5, 6, 7, 0.0, 3)
    nb.copy_heads_into(wrapper, mha)
    x = torch.randn(2, 7, 5, generator=generator())
    assert torch.allclose(mha(x), wrapper(x), atol=TORCH)
    with pytest.raises(ValueError):
        nb.copy_heads_into(wrapper, nb.MultiHeadAttention(5, 6, 7, 0.0, 2))  # 3 heads vs 2


@pytest.mark.parametrize("qkv_bias", [False, True])
def test_load_into_torch_matches(qkv_bias: bool) -> None:
    torch.manual_seed(1851)
    mha = nb.MultiHeadAttention(8, 8, 6, 0.0, 2, qkv_bias=qkv_bias).eval()
    reference = nb.load_into_torch(mha)
    assert isinstance(reference, torch.nn.MultiheadAttention) and not reference.training
    x = torch.randn(3, 6, 8, generator=generator())  # (B, T, C)
    blocked = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)  # True = may not attend
    expected, expected_weights = reference(
        x, x, x, attn_mask=blocked, need_weights=True, average_attn_weights=False
    )
    assert torch.allclose(mha(x), expected, atol=TORCH)
    assert torch.allclose(mha.attn_weights, expected_weights, atol=TORCH)
