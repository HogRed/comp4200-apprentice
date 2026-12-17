"""Public tests for week 10. Run: uv run pytest projects/week10-winding-the-mainspring"""

import copy
import math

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

# Deck 01's three probability rows over a vocabulary of 4; the targets are 0, 1 and 2.
ROWS = torch.tensor(
    [
        [0.5, 0.25, 0.125, 0.125],
        [0.25, 0.25, 0.25, 0.25],
        [0.125, 0.125, 0.125, 0.625],
        [0.25, 0.25, 0.25, 0.25],
    ]
)  # (V, V); row 3 only fills the table

DECK = 1e-4  # against the decks' 4-decimal values
PART = 1e-6  # the loss and the optimizer against their PyTorch twins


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


class FixedLogits(nn.Module):
    """Returns the same (B, T, V) logits whatever it is given, as a learnable parameter."""

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.logits = nn.Parameter(logits.clone())

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        assert idx.shape == self.logits.shape[:2], "the model must be given the input batch"
        return self.logits


class RowsModel(nn.Module):
    """Logits are ln of ROWS[token]: token 0 predicts 0 with p 0.5, 1 predicts 1 with 0.25, ..."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("log_rows", ROWS.log())

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.log_rows[idx]  # (B, T) -> (B, T, V)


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


def rows_batches() -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Three one-token batches scored by RowsModel at ln 2, ln 4 and ln 8."""
    return [(torch.tensor([[k]]), torch.tensor([[k]])) for k in range(3)]


def windows(stream: list[int], context: int, stride: int) -> TensorDataset:
    """(x, y) windows over a token stream, y shifted one token, as week 6's TokenWindows."""
    ids = torch.tensor(stream)
    chunks = ids.unfold(0, context + 1, stride)  # (windows, T + 1)
    return TensorDataset(chunks[:, :-1], chunks[:, 1:])


def set_grads(params: list[torch.Tensor], g: torch.Generator) -> None:
    for p in params:
        p.grad = torch.randn(p.shape, generator=g, dtype=p.dtype)


# ---------------------------------------------------------------- Part A


def test_p9_model_ready() -> None:
    # Not scored in P10: checks the pasted P9 code (grading.md).
    torch.manual_seed(1851)
    model = nb.GPTModel(TINY).eval()
    idx = torch.randint(0, 50, (2, 5), generator=generator())  # (B, T)
    assert model(idx).shape == (2, 5, 50)  # (B, T, V)
    norm = nb.LayerNorm(4)
    out = norm(torch.tensor([1.0, 1.0, 3.0, 3.0]))
    assert torch.allclose(out, torch.tensor([-1.0, -1.0, 1.0, 1.0]), atol=DECK)
    out = nb.generate_text_simple(model, idx, 3, 8)
    assert out.shape == (2, 8)


# ---------------------------------------------------------------- Part B


def test_loss_deck() -> None:
    logits = ROWS[:3].log().unsqueeze(0)  # (1, 3, 4): logits = ln p
    model = FixedLogits(logits)
    loss = nb.calc_loss_batch(
        torch.zeros(1, 3, dtype=torch.long), torch.tensor([[0, 1, 2]]), model, "cpu"
    )
    assert loss.item() == pytest.approx(1.3863, abs=DECK)  # mean of 0.6931, 1.3863, 2.0794


def test_loss_matches_torch() -> None:
    g = generator()
    logits = torch.randn(2, 5, 50, generator=g) * 3  # (B, T, V)
    x = torch.randint(0, 50, (2, 5), generator=g)
    y = torch.randint(0, 50, (2, 5), generator=g)
    loss = nb.calc_loss_batch(x, y, FixedLogits(logits), "cpu")
    expected = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    assert loss.item() == pytest.approx(expected.item(), abs=PART)


def test_loss_is_scalar_and_differentiable() -> None:
    g = generator()
    model = FixedLogits(torch.randn(2, 4, 10, generator=g))
    x = torch.randint(0, 10, (2, 4), generator=g)
    y = torch.randint(0, 10, (2, 4), generator=g)
    loss = nb.calc_loss_batch(x, y, model, "cpu")
    assert loss.shape == ()
    assert loss.requires_grad
    loss.backward()
    assert model.logits.grad is not None and model.logits.grad.shape == (2, 4, 10)


def test_loss_loader_mean_and_num_batches() -> None:
    model = RowsModel()
    batches = rows_batches()  # losses ln 2, ln 4, ln 8
    assert nb.calc_loss_loader(batches, model, "cpu") == pytest.approx(math.log(4), abs=DECK)
    first_two = (math.log(2) + math.log(4)) / 2  # 1.0397
    assert nb.calc_loss_loader(batches, model, "cpu", num_batches=2) == pytest.approx(
        first_two, abs=DECK
    )
    assert math.isnan(nb.calc_loss_loader([], model, "cpu"))


def test_perplexity() -> None:
    assert nb.perplexity(math.log(4)) == pytest.approx(4.0)
    assert nb.perplexity(0.0) == pytest.approx(1.0)


# ---------------------------------------------------------------- Part C


def test_adamw_deck() -> None:
    # Deck 02: θ = 1, gradient 0.5 at both steps, lr 0.1, default betas.
    for weight_decay, expected in ((0.1, (0.89, 0.7811)), (0.0, (0.9, 0.8))):
        theta = nn.Parameter(torch.tensor([1.0]))
        optimizer = nb.AdamW([theta], lr=0.1, weight_decay=weight_decay)
        for value in expected:
            theta.grad = torch.tensor([0.5])
            optimizer.step()
            assert theta.item() == pytest.approx(value, abs=DECK), weight_decay


def test_adamw_matches_torch() -> None:
    torch.manual_seed(1851)
    mine = nn.Linear(4, 3)
    theirs = copy.deepcopy(mine)
    settings = {"lr": 1e-2, "betas": (0.8, 0.99), "weight_decay": 0.05}
    optimizer = nb.AdamW(mine.parameters(), **settings)
    reference = torch.optim.AdamW(theirs.parameters(), **settings)
    g = generator()
    for _ in range(5):
        set_grads(list(mine.parameters()), g)
        for p, q in zip(mine.parameters(), theirs.parameters()):
            q.grad = p.grad.clone()
        optimizer.step()
        reference.step()
    for p, q in zip(mine.parameters(), theirs.parameters()):
        assert torch.allclose(p, q, atol=PART)


def test_adamw_skips_params_without_grad() -> None:
    used = nn.Parameter(torch.tensor([1.0, 2.0]))
    unused = nn.Parameter(torch.tensor([3.0, 4.0]))
    optimizer = nb.AdamW([used, unused], lr=0.1, weight_decay=0.1)
    used.grad = torch.tensor([0.5, -0.5])
    optimizer.step()
    assert torch.equal(unused.detach(), torch.tensor([3.0, 4.0]))  # not even decayed
    assert not torch.allclose(used.detach(), torch.tensor([1.0, 2.0]))


def test_adamw_zero_grad() -> None:
    layer = nn.Linear(3, 2)
    optimizer = nb.AdamW(layer.parameters())
    layer(torch.ones(1, 3)).sum().backward()
    assert all(p.grad is not None for p in layer.parameters())
    optimizer.zero_grad()
    assert all(p.grad is None for p in layer.parameters())


# ---------------------------------------------------------------- Part D


def test_evaluate_model_restores_train_mode() -> None:
    model = RowsModel().train()
    train_loss, val_loss = nb.evaluate_model(model, rows_batches(), rows_batches()[::-1], "cpu", 2)
    assert model.training
    assert train_loss == pytest.approx((math.log(2) + math.log(4)) / 2, abs=DECK)  # first 2
    assert val_loss == pytest.approx((math.log(8) + math.log(4)) / 2, abs=DECK)


def test_train_model_simple_lowers_loss() -> None:
    torch.manual_seed(1851)
    model = TinyLM()
    train = windows([i % 10 for i in range(600)], 8, 8)  # 74 windows
    val = windows([i % 10 for i in range(100)], 8, 8)  # 12 windows
    assert (len(train), len(val)) == (74, 12)
    train_loader = DataLoader(
        train, batch_size=8, shuffle=True, drop_last=True, generator=generator()
    )
    val_loader = DataLoader(val, batch_size=8, shuffle=False, drop_last=False)
    assert len(train_loader) == 9  # 74 = 9 * 8 + 2, the last 2 dropped
    # PyTorch's optimizer, so a bug in your AdamW is not charged here as well.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    train_losses, val_losses, tokens_seen = nb.train_model_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        "cpu",
        2,
        4,
        2,
        "The master looked at",
        StubTokenizer(),
    )
    # 18 steps, evaluated at global steps 0, 4, 8, 12, 16: (18 - 1) // 4 + 1 = 5.
    assert len(train_losses) == len(val_losses) == 5
    assert train_losses[-1] < train_losses[0]
    assert tokens_seen == [64, 320, 576, 832, 1088]  # (step + 1) * 8 * 8
