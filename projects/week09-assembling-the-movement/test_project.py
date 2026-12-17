"""Public tests for week 9. Run: uv run pytest projects/week09-assembling-the-movement"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from atelier.nbimport import load_exports, project_notebook

nb = load_exports(project_notebook(__file__))

# The configs the tests build: small enough to run in milliseconds.
TINY = {
    "vocab_size": 50,
    "context_length": 8,
    "emb_dim": 16,
    "n_heads": 2,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}
SMALL = {
    "vocab_size": 50,
    "context_length": 6,
    "emb_dim": 16,
    "n_heads": 4,
    "n_layers": 1,
    "drop_rate": 0.0,
    "qkv_bias": False,
}

# Week 8 deck 01's three tokens of width 2 ([river, Geneva, bank]) and the nn.Linear weights (D, C)
# that give its queries, keys and values; A and Z are its causal weights and outputs.
X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # (T, C)
LINEAR_WEIGHTS = {
    "W_query": torch.tensor([[1.0, 0.0], [1.0, 1.0]]),
    "W_key": torch.eye(2),
    "W_value": torch.tensor([[1.0, 0.0], [0.0, 2.0]]),
}
A = torch.tensor([[1.0, 0.0, 0.0], [0.3302, 0.6698, 0.0], [0.1400, 0.2840, 0.5760]])  # (T, T)
Z = torch.tensor([[1.0, 0.0], [0.3302, 1.3395], [0.7160, 1.7199]])  # (T, D)

# Deck 02's feed-forward block, 2 -> 8 -> 2, no biases.
W1 = torch.tensor(
    [
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
        [2.0, 0.0],
        [0.0, 2.0],
        [0.0, 0.0],
        [0.0, 0.0],
    ]
)  # (8, 2), nn.Linear's (out, in)
W2 = torch.tensor(
    [[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]]
)

BLOCK_KEYS = [
    "att.W_query.weight",
    "att.W_key.weight",
    "att.W_value.weight",
    "att.out_proj.weight",
    "att.out_proj.bias",
    "ff.layers.0.weight",
    "ff.layers.0.bias",
    "ff.layers.2.weight",
    "ff.layers.2.bias",
    "norm1.scale",
    "norm1.shift",
    "norm2.scale",
    "norm2.shift",
]

DECK = 1e-4  # against the decks' 4-decimal values
PART = 1e-6  # one part against its PyTorch twin
BLOCK = 1e-5  # a block or a model: more operations, more rounding


def generator(seed: int = 1851) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def blocked(T: int) -> torch.Tensor:
    """(T, T) bool, True above the diagonal: the positions a query may not attend to."""
    return torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)


def roughen(block: nn.Module, g: torch.Generator) -> None:
    """Give the LayerNorms and out_proj's bias values other than their 1 and 0 starts."""
    with torch.no_grad():
        for norm in (block.norm1, block.norm2):
            norm.scale.copy_(1 + 0.3 * torch.randn(norm.scale.shape, generator=g))
            norm.shift.copy_(0.3 * torch.randn(norm.shift.shape, generator=g))
        block.att.out_proj.bias.copy_(0.3 * torch.randn(block.att.out_proj.bias.shape, generator=g))


def load_block_into_torch(block: nn.Module, cfg: dict) -> nn.TransformerEncoderLayer:
    """PyTorch's encoder layer holding one TransformerBlock's weights (deck 02's weight map).

    Call it with src_mask=blocked(T) and is_causal=True. The activation is passed as a
    function: an nn.GELU module lets the layer take its fused fast path with gradients off,
    which lands about 1e-4 to a few times 1e-3 away (deck 02 shows the pitfall; Thursday's
    class measured 1.37e-3).
    """
    C = cfg["emb_dim"]
    layer = nn.TransformerEncoderLayer(
        C,
        cfg["n_heads"],
        4 * C,
        dropout=0.0,
        activation=lambda t: F.gelu(t, approximate="tanh"),
        batch_first=True,
        norm_first=True,
    )
    att = block.att
    with torch.no_grad():
        # (3C, C): the query rows, then key, then value, each in nn.Linear's (out, in) layout.
        layer.self_attn.in_proj_weight.copy_(
            torch.cat([att.W_query.weight, att.W_key.weight, att.W_value.weight])
        )
        layer.self_attn.in_proj_bias.zero_()  # qkv_bias=False
        layer.self_attn.out_proj.weight.copy_(att.out_proj.weight)
        layer.self_attn.out_proj.bias.copy_(att.out_proj.bias)
        layer.linear1.weight.copy_(block.ff.layers[0].weight)
        layer.linear1.bias.copy_(block.ff.layers[0].bias)
        layer.linear2.weight.copy_(block.ff.layers[2].weight)
        layer.linear2.bias.copy_(block.ff.layers[2].bias)
        layer.norm1.weight.copy_(block.norm1.scale)
        layer.norm1.bias.copy_(block.norm1.shift)
        layer.norm2.weight.copy_(block.norm2.scale)
        layer.norm2.bias.copy_(block.norm2.shift)
    return layer.eval()


class NextTokenStub(nn.Module):
    """A stand-in model over V = 10 tokens: at each position the top score is (token + 1) mod V.

    It records the longest input it was given and refuses one longer than max_len.
    """

    def __init__(self, max_len: int = 1000) -> None:
        super().__init__()
        self.max_len = max_len
        self.longest = 0

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        assert idx.shape[1] <= self.max_len, f"fed {idx.shape[1]} positions"
        self.longest = max(self.longest, idx.shape[1])
        # A clear winner, but close enough that sampling would often pick another token.
        logits = torch.zeros(*idx.shape, 10)  # (B, T, V)
        return logits.scatter(-1, ((idx + 1) % 10).unsqueeze(-1), 0.5)


# ---------------------------------------------------------------- Part A


def test_p8_attention_ready() -> None:
    # Not scored in P9: checks the pasted P8 code (grading.md).
    module = nb.MultiHeadAttention(2, 2, 3, 0.0, 1)
    with torch.no_grad():
        for name, weight in LINEAR_WEIGHTS.items():
            getattr(module, name).weight.copy_(weight)
        nn.init.eye_(module.out_proj.weight)
        module.out_proj.bias.zero_()
    out = module(X.unsqueeze(0))  # (1, T, C)
    assert torch.allclose(module.attn_weights[0, 0], A, atol=DECK)
    assert torch.allclose(out[0], Z, atol=DECK)


# ---------------------------------------------------------------- Part B


def test_layernorm_deck() -> None:
    norm = nb.LayerNorm(4)
    x = torch.tensor([1.0, 1.0, 3.0, 3.0])
    assert torch.allclose(norm(x), torch.tensor([-1.0, -1.0, 1.0, 1.0]), atol=DECK)
    with torch.no_grad():
        norm.scale.fill_(2.0)
        norm.shift.fill_(0.5)
    assert torch.allclose(norm(x), torch.tensor([-1.5, -1.5, 2.5, 2.5]), atol=DECK)


def test_layernorm_matches_torch() -> None:
    g = generator()
    norm = nb.LayerNorm(8)
    reference = nn.LayerNorm(8)
    with torch.no_grad():
        norm.scale.copy_(torch.randn(8, generator=g))
        norm.shift.copy_(torch.randn(8, generator=g))
        reference.weight.copy_(norm.scale)
        reference.bias.copy_(norm.shift)
    x = torch.randn(2, 5, 8, generator=g) * 3 + 1  # (B, T, C)
    out = norm(x)
    assert out.shape == (2, 5, 8)
    assert torch.allclose(out, reference(x), atol=PART)


def test_layernorm_flat_row() -> None:
    out = nb.LayerNorm(4)(torch.tensor([2.0, 2.0, 2.0, 2.0]))
    assert not torch.isnan(out).any()
    assert torch.allclose(out, torch.zeros(4), atol=PART)


# ---------------------------------------------------------------- Part C


def test_gelu_deck() -> None:
    out = nb.GELU()(torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]))
    expected = torch.tensor([-0.0454, -0.1588, 0.0, 0.8412, 1.9546])
    assert torch.allclose(out, expected, atol=DECK)


def test_gelu_matches_torch() -> None:
    x = torch.linspace(-3, 3, 13)
    assert torch.allclose(nb.GELU()(x), nn.GELU(approximate="tanh")(x), atol=PART)


def test_feedforward_deck() -> None:
    ff = nb.FeedForward({"emb_dim": 2})
    with torch.no_grad():
        ff.layers[0].weight.copy_(W1)
        ff.layers[0].bias.zero_()
        ff.layers[2].weight.copy_(W2)
        ff.layers[2].bias.zero_()
    out = ff(torch.tensor([1.0, -1.0]))
    assert torch.allclose(out, torch.tensor([2.6370, 0.6370]), atol=DECK)


def test_feedforward_shapes_and_names() -> None:
    torch.manual_seed(1851)
    ff = nb.FeedForward({"emb_dim": 8})
    first, middle, last = ff.layers
    assert isinstance(first, nn.Linear) and (first.in_features, first.out_features) == (8, 32)
    assert isinstance(middle, nb.GELU)
    assert isinstance(last, nn.Linear) and (last.in_features, last.out_features) == (32, 8)
    x = torch.randn(2, 3, 8, generator=generator())  # (B, T, C)
    out = ff(x)
    assert out.shape == (2, 3, 8)
    reference = nn.Sequential(nn.Linear(8, 32), nn.GELU(approximate="tanh"), nn.Linear(32, 8))
    reference.load_state_dict(ff.layers.state_dict())
    assert torch.allclose(out, reference(x), atol=PART)


# ---------------------------------------------------------------- Part D


def test_block_zero_parts_identity() -> None:
    torch.manual_seed(1851)
    block = nb.TransformerBlock(SMALL).eval()
    roughen(block, generator())
    with torch.no_grad():
        for layer in (block.att.out_proj, block.ff.layers[2]):
            layer.weight.zero_()
            layer.bias.zero_()
    x = torch.randn(2, 6, 16, generator=generator(1852))
    assert torch.equal(block(x), x)


def test_block_matches_torch() -> None:
    torch.manual_seed(1851)
    block = nb.TransformerBlock(SMALL).eval()
    roughen(block, generator())
    layer = load_block_into_torch(block, SMALL)
    x = torch.randn(2, 6, 16, generator=generator(1852))  # (B, T, C), T = context_length
    out = block(x)
    assert out.shape == (2, 6, 16)
    expected = layer(x, src_mask=blocked(6), is_causal=True)
    assert torch.allclose(out, expected, atol=BLOCK)


def test_block_state_dict_names() -> None:
    torch.manual_seed(1851)
    block = nb.TransformerBlock(SMALL)
    assert list(block.state_dict()) == BLOCK_KEYS


# ---------------------------------------------------------------- Part E


def test_gpt_shapes() -> None:
    torch.manual_seed(1851)
    model = nb.GPTModel(TINY).eval()
    idx = torch.randint(0, 50, (2, 5), generator=generator())  # (B, T)
    assert model(idx).shape == (2, 5, 50)  # (B, T, V)


def test_gpt_parameter_count() -> None:
    with torch.device("meta"):  # shapes only: no 652 MB allocated
        model = nb.GPTModel(nb.GPT_CONFIG_124M)
    assert nb.count_parameters(model) == 163_009_536
    assert model.out_head.weight.numel() == 38_597_376


def test_gpt_state_dict_names() -> None:
    torch.manual_seed(1851)
    model = nb.GPTModel(TINY)
    expected = [
        "tok_emb.weight",
        "pos_emb.weight",
        *[f"trf_blocks.{i}.{key}" for i in range(2) for key in BLOCK_KEYS],
        "final_norm.scale",
        "final_norm.shift",
        "out_head.weight",
    ]
    assert list(model.state_dict()) == expected


def test_generate_greedy_stub() -> None:
    torch.manual_seed(1851)
    out = nb.generate_text_simple(NextTokenStub(), torch.tensor([[3]]), 4, 8)
    assert torch.equal(out, torch.tensor([[3, 4, 5, 6, 7]]))
    prompt = torch.tensor([[1, 2, 3], [7, 8, 9]])  # (B, T) = (2, 3)
    assert nb.generate_text_simple(NextTokenStub(), prompt, 2, 8).shape == (2, 5)


def test_generate_crops_context() -> None:
    stub = NextTokenStub(max_len=4)
    prompt = torch.arange(10).unsqueeze(0)  # (1, 10), longer than context_size
    out = nb.generate_text_simple(stub, prompt, 3, 4)
    assert stub.longest == 4
    assert torch.equal(out[0, 10:], torch.tensor([0, 1, 2]))  # 9 + 1 = 10 = 0 (mod 10)


# ---------------------------------------------------------------- Part F


def test_activation_spread_length() -> None:
    torch.manual_seed(1851)
    blocks = [nb.TransformerBlock(TINY).eval() for _ in range(3)]
    x = torch.randn(1, 5, 16, generator=generator(1852))
    spreads = nb.activation_spread(blocks, x)
    assert len(spreads) == 4
    assert all(isinstance(s, float) for s in spreads)
    assert spreads[0] == pytest.approx(x.std().item())
