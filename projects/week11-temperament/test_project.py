"""Public tests for week 11. Run: uv run pytest projects/week11-temperament"""

import math
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from atelier.nbimport import load_exports, project_notebook

nb = load_exports(project_notebook(__file__))

# Week 9's small config: a GPT that runs in milliseconds.
TINY = {
    "vocab_size": 50,
    "context_length": 8,
    "emb_dim": 16,
    "n_heads": 2,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}
# A pocket GPT-2: GPT-2's shape rules (q/k/v biases, no dropout) at a size that runs at once.
TINY2 = {
    "vocab_size": 50,
    "context_length": 8,
    "emb_dim": 8,
    "n_heads": 2,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": True,
}

DECK = 1e-4  # against the decks' 4-decimal values
PART = 1e-6  # a part against its PyTorch twin
PROMPT = "The master looked at"


def generator(seed: int = 1851) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


class StubTokenizer:
    """Stands in for GPT-2's tokenizer offline: one id per character, ids below vocab_size."""

    def __init__(self, vocab_size: int = 50) -> None:
        self.vocab_size = vocab_size

    def encode(self, text: str, allowed_special: object = None) -> list[int]:
        return [ord(c) % self.vocab_size for c in text]

    def decode(self, ids: list[int]) -> str:
        return " ".join(map(str, ids))


class TinyLM(nn.Module):
    """A one-layer language model with LLMFS's attribute names: no P9 code needed."""

    def __init__(self) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(50, 16)
        self.pos_emb = nn.Embedding(8, 16)
        self.out_head = nn.Linear(16, 50)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.shape[1]
        positions = self.pos_emb(torch.arange(T, device=idx.device))  # (T, C)
        return self.out_head(self.tok_emb(idx) + positions)  # (B, T, V)


class NextToken(nn.Module):
    """Scores token + 1 highest (2.0), token + 2 next (1.0), the rest 0, modulo V."""

    def __init__(self, V: int = 10) -> None:
        super().__init__()
        self.V = V
        self.windows: list[torch.Tensor] = []

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        self.windows.append(idx.clone())
        logits = torch.zeros(*idx.shape, self.V)  # (B, T, V)
        logits.scatter_(-1, ((idx + 1) % self.V).unsqueeze(-1), 2.0)
        logits.scatter_(-1, ((idx + 2) % self.V).unsqueeze(-1), 1.0)
        return logits


class TableModel(nn.Module):
    """Logits for each position are a fixed random row of a (V, V) table, picked by its token."""

    def __init__(self, V: int = 10, seed: int = 1851) -> None:
        super().__init__()
        self.register_buffer("table", torch.randn(V, V, generator=generator(seed)) * 2)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.table[idx]  # (B, T) -> (B, T, V)


class FixedRow(nn.Module):
    """The same logits row at every position of every window."""

    def __init__(self, row: list[float]) -> None:
        super().__init__()
        self.register_buffer("row", torch.tensor(row))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.row.expand(*idx.shape, -1)  # (B, T, V)


def reference_sampled(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float,
    top_k: int,
    g: torch.Generator,
) -> torch.Tensor:
    """LLMFS 5.3.3's order with one u per row: crop, last position, top-k, T, softmax, draw."""
    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits = model(idx[:, -context_size:])[:, -1, :]  # (B, V)
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]  # (B, 1)
        logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = torch.softmax(logits / temperature, dim=-1)  # (B, V)
        u = torch.rand(idx.shape[0], generator=g)  # (B,): one draw per row
        cdf = probs.cumsum(dim=-1)  # (B, V)
        u = u * cdf[:, -1]
        next_id = (cdf <= u.unsqueeze(-1)).sum(dim=-1, keepdim=True)  # (B, 1)
        idx = torch.cat([idx, next_id], dim=1)
    return idx


def fake_gpt2(cfg: dict, seed: int = 1851) -> dict[str, torch.Tensor]:
    """Random tensors under GPT-2's own names and Conv1D (in, out) layout, at the size of cfg."""
    g = generator(seed)
    C, V, P = cfg["emb_dim"], cfg["vocab_size"], cfg["context_length"]

    def rand(*shape: int) -> torch.Tensor:
        return 0.5 * torch.randn(*shape, generator=g)

    params = {"wte.weight": rand(V, C), "wpe.weight": rand(P, C)}
    for b in range(cfg["n_layers"]):
        params |= {
            f"h.{b}.ln_1.weight": rand(C),
            f"h.{b}.ln_1.bias": rand(C),
            f"h.{b}.attn.c_attn.weight": rand(C, 3 * C),  # (in, out): q, k, v side by side
            f"h.{b}.attn.c_attn.bias": rand(3 * C),
            f"h.{b}.attn.c_proj.weight": rand(C, C),
            f"h.{b}.attn.c_proj.bias": rand(C),
            f"h.{b}.ln_2.weight": rand(C),
            f"h.{b}.ln_2.bias": rand(C),
            f"h.{b}.mlp.c_fc.weight": rand(C, 4 * C),
            f"h.{b}.mlp.c_fc.bias": rand(4 * C),
            f"h.{b}.mlp.c_proj.weight": rand(4 * C, C),
            f"h.{b}.mlp.c_proj.bias": rand(C),
        }
    params |= {"ln_f.weight": rand(C), "ln_f.bias": rand(C)}
    return params


def gpt2_forward(params: dict[str, torch.Tensor], cfg: dict, idx: torch.Tensor) -> torch.Tensor:
    """GPT-2's forward pass in its own layout: x @ W + b with W stored (in, out)."""
    C, H = cfg["emb_dim"], cfg["n_heads"]
    B, T = idx.shape
    x = params["wte.weight"][idx] + params["wpe.weight"][:T]  # (B, T, C)
    blocked = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    for b in range(cfg["n_layers"]):

        def p(name: str, b: int = b) -> torch.Tensor:
            return params[f"h.{b}.{name}"]

        h = F.layer_norm(x, (C,), p("ln_1.weight"), p("ln_1.bias"), 1e-5)
        qkv = h @ p("attn.c_attn.weight") + p("attn.c_attn.bias")  # (B, T, 3C)
        q, k, v = (
            part.view(B, T, H, C // H).transpose(1, 2) for part in qkv.split(C, dim=-1)
        )  # (B, H, T, C/H)
        scores = (q @ k.transpose(-2, -1) / math.sqrt(C // H)).masked_fill(blocked, float("-inf"))
        z = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, T, C)
        x = x + z @ p("attn.c_proj.weight") + p("attn.c_proj.bias")
        h = F.layer_norm(x, (C,), p("ln_2.weight"), p("ln_2.bias"), 1e-5)
        hidden = F.gelu(h @ p("mlp.c_fc.weight") + p("mlp.c_fc.bias"), approximate="tanh")
        x = x + hidden @ p("mlp.c_proj.weight") + p("mlp.c_proj.bias")
    x = F.layer_norm(x, (C,), params["ln_f.weight"], params["ln_f.bias"], 1e-5)
    return x @ params["wte.weight"].T  # (B, T, V): GPT-2's head is the embedding


def llmfs_forward(model: nn.Module, idx: torch.Tensor) -> torch.Tensor:
    """P9's GPTModel forward, rebuilt from the model's own weights with PyTorch's functions.

    Reads only the parameters (by LLMFS's names), so it checks the pasted forward code without
    trusting any of it: no dropout (eval mode), LayerNorm with eps 1e-5, GELU in the tanh form.
    """
    C, H = model.tok_emb.weight.shape[1], model.trf_blocks[0].att.num_heads
    B, T = idx.shape
    x = model.tok_emb.weight[idx] + model.pos_emb.weight[:T]  # (B, T, C)
    blocked = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    for block in model.trf_blocks:
        att, ff = block.att, block.ff
        h = F.layer_norm(x, (C,), block.norm1.scale, block.norm1.shift, 1e-5)
        q, k, v = (
            F.linear(h, layer.weight, layer.bias).view(B, T, H, C // H).transpose(1, 2)
            for layer in (att.W_query, att.W_key, att.W_value)
        )  # (B, H, T, C/H)
        scores = (q @ k.transpose(-2, -1) / math.sqrt(C // H)).masked_fill(blocked, float("-inf"))
        z = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, T, C)  # (B, T, C)
        x = x + F.linear(z, att.out_proj.weight, att.out_proj.bias)
        h = F.layer_norm(x, (C,), block.norm2.scale, block.norm2.shift, 1e-5)
        hidden = F.gelu(F.linear(h, ff.layers[0].weight, ff.layers[0].bias), approximate="tanh")
        x = x + F.linear(hidden, ff.layers[2].weight, ff.layers[2].bias)
    x = F.layer_norm(x, (C,), model.final_norm.scale, model.final_norm.shift, 1e-5)
    return F.linear(x, model.out_head.weight)  # (B, T, V)


def windows(stream: list[int], context: int, stride: int) -> TensorDataset:
    """(x, y) windows over a token stream, y shifted one token, as week 6's TokenWindows."""
    ids = torch.tensor(stream)
    chunks = ids.unfold(0, context + 1, stride)  # (windows, T + 1)
    return TensorDataset(chunks[:, :-1], chunks[:, 1:])


class RecordingAdamW(torch.optim.AdamW):
    """torch.optim.AdamW that notes the learning rate each step is taken with."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.seen: list[float] = []

    def step(self, closure: object = None) -> object:
        self.seen.append(self.param_groups[0]["lr"])
        return super().step(closure)


# ---------------------------------------------------------------- Part A


def test_p10_ready() -> None:
    # Not scored in P11: checks the pasted P9 and P10 code (grading.md).
    torch.manual_seed(1851)
    model = nb.GPTModel(TINY).eval()
    idx = torch.randint(0, 50, (2, 5), generator=generator())  # (B, T)
    with torch.no_grad():
        logits = model(idx)
        expected = llmfs_forward(model, idx)
    assert logits.shape == (2, 5, 50)  # (B, T, V)
    # The same weights through a reference forward pass: a block skipped or zeroed shows here.
    assert torch.allclose(logits, expected, atol=DECK)
    out = nb.LayerNorm(4)(torch.tensor([1.0, 1.0, 3.0, 3.0]))
    assert torch.allclose(out, torch.tensor([-1.0, -1.0, 1.0, 1.0]), atol=DECK)
    assert nb.generate_text_simple(model, idx, 3, 8).shape == (2, 8)
    rows = torch.tensor([[0.5, 0.25, 0.125, 0.125], [0.25] * 4, [0.125, 0.125, 0.125, 0.625]])

    class Rows(nn.Module):
        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            return rows.log().unsqueeze(0)  # (1, 3, 4): logits = ln p

    loss = nb.calc_loss_batch(
        torch.zeros(1, 3, dtype=torch.long), torch.tensor([[0, 1, 2]]), Rows(), "cpu"
    )
    assert loss.item() == pytest.approx(math.log(4), abs=DECK)
    assert nb.perplexity(math.log(4)) == pytest.approx(4.0)


# ---------------------------------------------------------------- Part B


def test_sample_index_deck() -> None:
    probs = torch.tensor([[0.5, 0.3, 0.2]]).repeat(4, 1)  # (B, V)
    u = torch.tensor([0.31, 0.62, 0.95, 0.5])  # (B,); 0.5 sits on the first cut
    picked = nb.sample_index(probs, u)
    assert picked.shape == (4, 1) and picked.dtype == torch.long
    assert picked.flatten().tolist() == [0, 1, 2, 1]
    # A top-k row: the two dropped tokens are never drawn, even with u next to 1.
    kept = torch.softmax(torch.tensor([[2.0, 1.0, float("-inf"), float("-inf")]]), dim=-1)
    assert torch.allclose(kept, torch.tensor([[0.7311, 0.2689, 0.0, 0.0]]), atol=DECK)
    assert nb.sample_index(kept, torch.tensor([0.9999999])).item() == 1
    # A row whose sum fell a hair short of 1: u is scaled by it, so no index past the row.
    short = torch.tensor([[0.5, 0.4999, 0.0, 0.0]])
    assert nb.sample_index(short, torch.tensor([0.99995])).item() == 1


def test_temperature_deck() -> None:
    z = torch.tensor([[2.0, 1.0, 0.0]])  # (B, V)
    expected = {
        1.0: [0.6652, 0.2447, 0.0900],
        0.5: [0.8668, 0.1173, 0.0159],
        2.0: [0.5065, 0.3072, 0.1863],
    }
    for temperature, row in expected.items():
        probs = nb.softmax_with_temperature(z, temperature)
        assert torch.allclose(probs, torch.tensor([row]), atol=DECK), temperature


def test_top_k_deck() -> None:
    z = torch.tensor([[2.0, 1.0, 0.0, -1.0]])  # (B, V)
    probs = torch.softmax(nb.top_k_filter(z, 2), dim=-1)
    assert torch.allclose(probs, torch.tensor([[0.7311, 0.2689, 0.0, 0.0]]), atol=DECK)
    assert probs[0, 2].item() == 0.0 and probs[0, 3].item() == 0.0  # exactly, not nearly


def test_generate_greedy_at_zero() -> None:
    prompts = torch.tensor([[3, 7], [0, 9]])  # (B, T)
    out = nb.generate(NextToken(), prompts, 5, 4, temperature=0.0)
    assert torch.equal(out, nb.generate_text_simple(NextToken(), prompts, 5, 4))
    assert out[0].tolist() == [3, 7, 8, 9, 0, 1, 2]
    # top-k leaves the top score in place, so greedy decoding does not change.
    assert torch.equal(nb.generate(NextToken(), prompts, 5, 4, temperature=0.0, top_k=2), out)


def test_generate_eos_stops() -> None:
    # Token 6 is the end token. One row: the loop stops before appending it.
    out = nb.generate(NextToken(), torch.tensor([[3]]), 10, 4, eos_id=6)
    assert out.tolist() == [[3, 4, 5]]
    # Two rows reach it together: the same.
    out = nb.generate(NextToken(), torch.tensor([[3], [3]]), 10, 4, eos_id=6)
    assert out.tolist() == [[3, 4, 5], [3, 4, 5]]
    # Only one row draws it: that row keeps it and the loop goes on.
    out = nb.generate(NextToken(), torch.tensor([[3], [5]]), 4, 4, eos_id=6)
    assert out.tolist() == [[3, 4, 5, 6, 7], [5, 6, 7, 8, 9]]


def test_generate_crops_context() -> None:
    model = NextToken()
    prompt = torch.tensor([[1, 2, 3, 4, 5, 6]])  # (1, 6): longer than the context of 3
    out = nb.generate(model, prompt, 4, 3)
    assert out.shape == (1, 10)
    assert len(model.windows) == 4
    for step, window in enumerate(model.windows):
        assert torch.equal(window, out[:, 3 + step : 6 + step]), step  # the last 3 tokens


def test_generate_sampling_frequencies() -> None:
    model = FixedRow([2.0, 1.0, 0.0])
    out = nb.generate(
        model, torch.zeros(2000, 1, dtype=torch.long), 1, 4, 1.0, generator=generator()
    )
    counts = torch.bincount(out[:, -1], minlength=3).float() / 2000
    assert torch.allclose(counts, torch.tensor([0.6652, 0.2447, 0.0900]), atol=0.04), counts


def test_generate_seeded_batch() -> None:
    prompts = torch.tensor([[1, 2], [3, 4]])  # (B, T) = (2, 2)
    out = nb.generate(TableModel(), prompts, 12, 4, temperature=0.5, top_k=2, generator=generator())
    expected = reference_sampled(TableModel(), prompts, 12, 4, 0.5, 2, generator())
    assert torch.equal(out, expected), (out, expected)


# ---------------------------------------------------------------- Part C


def test_save_load_roundtrip() -> None:
    torch.manual_seed(1851)
    model = TinyLM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randint(0, 50, (2, 8), generator=generator())  # (B, T)
    for _ in range(2):
        optimizer.zero_grad()
        model(x).pow(2).mean().backward()
        optimizer.step()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "keep.pt"
        nb.save_checkpoint(path, model, optimizer, epoch=2, losses=[1.5, 2.5])
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert {"model_state_dict", "optimizer_state_dict", "epoch", "losses"} <= set(saved)
        torch.manual_seed(1852)  # different starting weights
        fresh = TinyLM()
        fresh_optimizer = torch.optim.AdamW(fresh.parameters(), lr=1e-2)
        extra = nb.load_checkpoint(path, fresh, fresh_optimizer)
        assert extra == {"epoch": 2, "losses": [1.5, 2.5]}
        assert torch.equal(fresh(x), model(x))
        for p, q in zip(model.parameters(), fresh.parameters()):
            mine, theirs = optimizer.state[p], fresh_optimizer.state[q]
            assert torch.equal(mine["exp_avg"], theirs["exp_avg"])
            assert torch.equal(mine["exp_avg_sq"], theirs["exp_avg_sq"])
            assert float(theirs["step"]) == 2
        # The model alone: no optimizer entry, and nothing extra comes back.
        nb.save_checkpoint(path, model)
        assert "optimizer_state_dict" not in torch.load(path, weights_only=True)
        assert nb.load_checkpoint(path, TinyLM()) == {}


# ---------------------------------------------------------------- Part D


def test_assign_shapes() -> None:
    with pytest.raises(ValueError):
        nb.assign(torch.zeros(2, 3), torch.zeros(3, 2))
    right = torch.arange(6.0).view(2, 3)
    param = nb.assign(torch.zeros(2, 3), right)
    assert isinstance(param, nn.Parameter)
    assert torch.equal(param.detach(), right)
    assert param.data_ptr() != right.data_ptr()  # a copy: editing one leaves the other


def test_load_weights_tiny() -> None:
    params = fake_gpt2(TINY2)
    torch.manual_seed(1851)
    model = nb.GPTModel(TINY2).eval()
    nb.load_weights_into_gpt(model, params)
    idx = torch.randint(0, 50, (2, 6), generator=generator())  # (B, T)
    with torch.no_grad():
        logits = model(idx)
    assert torch.allclose(logits, gpt2_forward(params, TINY2, idx), atol=1e-5)
    assert model.out_head.weight is model.tok_emb.weight  # tied, as GPT-2


# ---------------------------------------------------------------- Part E


def test_lr_schedule_deck() -> None:
    # Deck 02: initial 0.0001, peak 0.001, min 0.0001, 4 warmup steps of 10 (to 4 decimals of lr
    # in units of 0.000001: 0.00094 is 0.0009397, 0.00016 is 0.0001603).
    deck = [
        0.0001,
        0.000325,
        0.00055,
        0.000775,
        0.001,
        0.00094,
        0.000775,
        0.00055,
        0.000325,
        0.00016,
    ]
    for step, expected in enumerate(deck):
        lr = nb.lr_at_step(step, 0.001, 0.0001, 0.0001, 4, 10)
        assert lr == pytest.approx(expected, abs=1e-6), step


def test_clip_deck_and_parity() -> None:
    a, b = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
    a.grad, b.grad = torch.tensor([3.0]), torch.tensor([4.0])
    norm = nb.clip_grad_norm([a, b], 1.0)
    assert float(norm) == pytest.approx(5.0, abs=PART)
    assert a.grad.item() == pytest.approx(0.6, abs=PART)
    assert b.grad.item() == pytest.approx(0.8, abs=PART)
    # Random gradients against PyTorch's, once clipped and once short enough to keep.
    for max_norm in (1.0, 100.0):
        torch.manual_seed(1851)
        mine, theirs = nn.Linear(4, 3), nn.Linear(4, 3)
        theirs.load_state_dict(mine.state_dict())
        g = generator()
        for p, q in zip(mine.parameters(), theirs.parameters()):
            p.grad = torch.randn(p.shape, generator=g)
            q.grad = p.grad.clone()
        norm = nb.clip_grad_norm(mine.parameters(), max_norm)
        expected = torch.nn.utils.clip_grad_norm_(theirs.parameters(), max_norm)
        assert float(norm) == pytest.approx(expected.item(), abs=PART)
        for p, q in zip(mine.parameters(), theirs.parameters()):
            assert torch.allclose(p.grad, q.grad, atol=PART), max_norm


def test_train_model_sets_lr_and_returns_four_lists() -> None:
    torch.manual_seed(1851)
    model = TinyLM()
    train = windows([i % 10 for i in range(600)], 8, 8)  # 74 windows
    val = windows([i % 10 for i in range(100)], 8, 8)  # 12 windows
    train_loader = DataLoader(
        train, batch_size=8, shuffle=True, drop_last=True, generator=generator()
    )
    val_loader = DataLoader(val, batch_size=8, shuffle=False, drop_last=False)
    assert len(train_loader) == 9  # 74 = 9 * 8 + 2, the last 2 dropped
    optimizer = RecordingAdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    result = nb.train_model(
        model,
        train_loader,
        val_loader,
        optimizer,
        "cpu",
        2,
        4,
        2,
        PROMPT,
        StubTokenizer(),
        warmup_steps=3,
        initial_lr=1e-3,
        min_lr=1e-4,
    )
    assert len(result) == 4
    train_losses, val_losses, tokens_seen, lrs = result
    # 18 steps, evaluated at global steps 0, 4, 8, 12, 16.
    assert len(train_losses) == len(val_losses) == 5
    assert tokens_seen == [64, 320, 576, 832, 1088]  # (step + 1) * 8 * 8
    expected = [nb.lr_at_step(s, 1e-2, 1e-3, 1e-4, 3, 18) for s in range(18)]
    assert lrs == pytest.approx(expected, abs=1e-12)
    assert optimizer.seen == pytest.approx(expected, abs=1e-12)  # each step used its rate
    assert train_losses[-1] < train_losses[0]
