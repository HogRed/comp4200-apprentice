"""Public tests for week 12. Run: uv run pytest projects/week12-a-machine-that-judges"""

import math
import random
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from atelier.nbimport import load_exports, project_notebook

nb = load_exports(project_notebook(__file__))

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
PAD = 49  # the padding id for every batch fed to TINY2 (its vocabulary is 0-49)

DECK = 1e-4  # against the decks' 4-decimal values
PART = 1e-6  # a part against its PyTorch twin

# Deck 01's three messages and their GPT-2 ids (tiktoken's "gpt2" encoding).
DECK_IDS = {
    "Win cash now": [16643, 5003, 783],
    "See you at six?": [6214, 345, 379, 2237, 30],
    "Call me": [14134, 502],
}


def generator(seed: int = 1851) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


class StubTokenizer:
    """Stands in for GPT-2's tokenizer offline: the deck's texts, with their real GPT-2 ids."""

    def __init__(self, table: dict[str, list[int]] | None = None) -> None:
        self.table = DECK_IDS if table is None else table

    def encode(self, text: str, allowed_special: object = None) -> list[int]:
        return list(self.table[text])

    def decode(self, ids: list[int]) -> str:
        return " ".join(map(str, ids))


# The same three texts with small ids, for TINY2: each GPT-2 id modulo 49, so below the pad.
SMALL_IDS = {text: [i % PAD for i in ids] for text, ids in DECK_IDS.items()}


def batch(rows: list[tuple[list[int], int]], T: int = 5) -> tuple[torch.Tensor, ...]:
    """(ids (B, T), lengths (B,), labels (B,)) from (tokens, label) rows, padded with PAD."""
    ids = torch.tensor([tokens + [PAD] * (T - len(tokens)) for tokens, _ in rows])
    lengths = torch.tensor([len(tokens) for tokens, _ in rows])
    labels = torch.tensor([label for _, label in rows])
    return ids, lengths, labels


class ParityJudge(nn.Module):
    """Logits from the token at each position alone: an odd id scores spam, an even id ham.

    Position t's logits are [0, 1] for an odd token and [1, 0] for an even one, so a message's
    prediction is the parity of the token that is read. The pad, 49, is odd: it reads as spam.
    """

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        odd = (idx % 2).float()  # (B, T)
        return torch.stack([1 - odd, odd], dim=-1)  # (B, T, 2)


class FixedRows(nn.Module):
    """Returns a fixed (B, T, K) logits tensor whatever ids it is given."""

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("logits", logits)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.logits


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
    """P9's GPTModel forward, rebuilt from the model's own weights with PyTorch's functions."""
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
    return F.linear(x, model.out_head.weight, model.out_head.bias)  # (B, T, out)


def write_sms(folder: Path) -> Path:
    """A tiny SMS Spam Collection file: ham, spam, a duplicate, a blank line, a tab in a text."""
    path = folder / "SMSSpamCollection"
    lines = [
        "ham\tSee you at six?",
        "spam\tWin cash now",
        "ham\tSee you at six?",  # a duplicate
        "",  # a blank line, skipped
        "spam\tReply\tSTOP now",  # the text itself holds a tab
        "ham\tMerci, à demain",  # not ASCII: the file is UTF-8
        "ham\tCall me",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def hand_trainable(C: int, K: int = 2) -> int:
    """One block, final_norm and a K-way head with bias, for width C (deck 02's sum)."""
    attention = 4 * (C * C + C)  # q, k, v and the output projection, each with a bias
    feed_forward = (C * 4 * C + 4 * C) + (4 * C * C + C)  # C -> 4C -> C, each with a bias
    norms = 2 * 2 * C  # norm1 and norm2: a scale and a shift each
    return attention + feed_forward + norms + 2 * C + (C * K + K)


# ---------------------------------------------------------------- Part A


def test_p11_ready() -> None:
    # Not scored in P12: checks the pasted P11 code (grading.md).
    torch.manual_seed(1851)
    model = nb.GPTModel(TINY2).eval()
    idx = torch.randint(0, 50, (3, 6), generator=generator())  # (B, T)
    with torch.no_grad():
        logits = model(idx)
        expected = llmfs_forward(model, idx)
    assert logits.shape == (3, 6, 50)  # (B, T, V)
    assert torch.allclose(logits, expected, atol=DECK)
    params = fake_gpt2(TINY2)
    nb.load_weights_into_gpt(model, params)
    with torch.no_grad():
        assert torch.allclose(model(idx), gpt2_forward(params, TINY2, idx), atol=1e-5)
    assert model.out_head.weight is model.tok_emb.weight  # tied, as GPT-2


# ---------------------------------------------------------------- Part B


def test_read_sms_first_tab() -> None:
    with tempfile.TemporaryDirectory() as folder:
        rows = nb.read_sms(write_sms(Path(folder)))
    assert rows == [
        (0, "See you at six?"),
        (1, "Win cash now"),
        (0, "See you at six?"),
        (1, "Reply\tSTOP now"),  # split at the first tab only
        (0, "Merci, à demain"),
        (0, "Call me"),
    ]
    assert all(isinstance(label, int) for label, _ in rows)


def test_drop_duplicates_keeps_first() -> None:
    rows = [(0, "a"), (1, "b"), (0, "a"), (1, "c"), (1, "b"), (0, "d")]
    assert nb.drop_duplicates(rows) == [(0, "a"), (1, "b"), (1, "c"), (0, "d")]
    # The text decides: the first copy is kept whatever label a later copy carries.
    assert nb.drop_duplicates([(0, "x"), (1, "x")]) == [(0, "x")]
    assert rows[2] == (0, "a")  # the input list is left as it was


def test_balance_and_split_sizes() -> None:
    ham = [(0, f"ham {i}") for i in range(4518)]
    spam = [(1, f"spam {i}") for i in range(653)]
    rows = ham[:2000] + spam + ham[2000:]
    rng = random.Random(1851)
    balanced = nb.balance(rows, rng)
    assert len(balanced) == 1306
    assert balanced[653:] == spam  # ham first, then every spam message in its order
    assert all(label == 0 for label, _ in balanced[:653])
    assert len(set(balanced[:653])) == 653
    train, val, test = nb.random_split(balanced, 0.7, 0.1, rng)
    assert (len(train), len(val), len(test)) == (914, 130, 262)
    assert sorted(train + val + test) == sorted(balanced)  # every row once, none lost
    assert train + val + test != balanced  # shuffled first
    # The shuffle is rng.shuffle on a copy, then cuts at int(): a twin generator with the same
    # seed shuffles to the same order, which is what the grading tests hold you to.
    shuffled = list(balanced)
    random.Random(5).shuffle(shuffled)
    split = nb.random_split(balanced, 0.7, 0.1, random.Random(5))
    assert split == (shuffled[:914], shuffled[914:1044], shuffled[1044:])
    with pytest.raises(ValueError):
        nb.balance(ham[:3] + spam[:5], random.Random(1851))


def test_dataset_pads_and_lengths() -> None:
    rows = [(1, "Win cash now"), (0, "See you at six?"), (0, "Call me")]
    data = nb.SpamDataset(rows, StubTokenizer())
    assert len(data) == 3 and data.max_length == 5  # the longest message
    ids, length, label = data[0]
    assert ids.dtype == length.dtype == label.dtype == torch.long
    assert ids.tolist() == [16643, 5003, 783, 50256, 50256]
    assert (length.item(), label.item()) == (3, 1)
    assert [data[i][1].item() for i in range(3)] == [3, 5, 2]
    assert data[2][0].tolist() == [14134, 502, 50256, 50256, 50256]
    # The training set's length for validation, even when a validation message is shorter.
    val = nb.SpamDataset([(0, "Call me")], StubTokenizer(), max_length=data.max_length)
    assert val[0][0].shape == (5,) and val.max_length == data.max_length
    # Batched: ids (B, T), lengths (B,), labels (B,).
    ids, lengths, labels = next(iter(DataLoader(data, batch_size=3)))
    assert ids.shape == (3, 5) and lengths.tolist() == [3, 5, 2] and labels.tolist() == [1, 0, 0]
    # Truncation: a longer message is cut, and its length is capped.
    short = nb.SpamDataset(rows, StubTokenizer(), max_length=4, pad_token_id=PAD)
    assert short.max_length == 4
    assert short[1][0].tolist() == [6214, 345, 379, 2237] and short[1][1].item() == 4
    assert short[2][0].tolist() == [14134, 502, PAD, PAD]


# ---------------------------------------------------------------- Part C


def test_last_token_logits_deck() -> None:
    t = torch.arange(5.0).view(1, 5, 1)  # (1, T, 1)
    Z = torch.cat([10 * t, 10 * t + 1], dim=-1).expand(3, 5, 2)  # (B, T, K): Z[b, t] = [10t, 10t+1]
    lengths = torch.tensor([3, 5, 2])
    picked = nb.last_token_logits(Z, lengths)
    assert picked.shape == (3, 2)
    assert picked.tolist() == [[20.0, 21.0], [40.0, 41.0], [10.0, 11.0]]  # rows 2, 4, 1
    # Rows that differ by message: each message's own row, B = 3, K = 2.
    Z = torch.randn(3, 5, 2, generator=generator())
    assert torch.equal(nb.last_token_logits(Z, lengths), Z[torch.arange(3), lengths - 1])
    for bad in ([0, 5, 2], [3, 6, 2]):
        with pytest.raises(ValueError):
            nb.last_token_logits(Z, torch.tensor(bad))


def test_make_classifier_freezes() -> None:
    torch.manual_seed(1851)
    model = nb.GPTModel(TINY2)
    assert nb.make_classifier(model) is model
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    expected = {
        name
        for name, _ in model.named_parameters()
        if name.startswith(("trf_blocks.1.", "final_norm.", "out_head."))
    }
    assert trainable == expected
    assert {"out_head.weight", "out_head.bias"} <= trainable
    assert model.out_head.weight.shape == (2, 8)  # (K, C): one row per class
    assert model.out_head.weight is not model.tok_emb.weight  # a new head, not tied
    assert nb.count_trainable(model) == hand_trainable(8) == 906
    # The head is made right after torch.manual_seed(1851).
    torch.manual_seed(1851)
    twin = nn.Linear(8, 2)
    assert torch.equal(model.out_head.weight, twin.weight)
    assert torch.equal(model.out_head.bias, twin.bias)
    ids, _, _ = batch([(SMALL_IDS[text], 0) for text in DECK_IDS])
    assert model(ids).shape == (3, 5, 2)  # (B, T, K)
    # The head goes where the model is: here a model on the meta device (shapes, no numbers).
    meta = nb.GPTModel(TINY2).to("meta")
    nb.make_classifier(meta, num_classes=3)
    assert meta.out_head.weight.device == next(meta.trf_blocks[0].parameters()).device
    assert meta.out_head.weight.shape == (3, 8)


# ---------------------------------------------------------------- Part D


def test_loss_and_accuracy_deck() -> None:
    # Each message's last real token scores [-1.5, 2.0]; every other position scores [0, 0].
    lengths = torch.tensor([3, 5, 2])
    logits = torch.zeros(3, 5, 2)  # (B, T, K)
    logits[torch.arange(3), lengths - 1] = torch.tensor([-1.5, 2.0])
    ids = torch.full((3, 5), PAD)
    model = FixedRows(logits)
    spam = nb.calc_loss_batch(ids, lengths, torch.tensor([1, 1, 1]), model, "cpu")
    ham = nb.calc_loss_batch(ids, lengths, torch.tensor([0, 0, 0]), model, "cpu")
    assert spam.item() == pytest.approx(0.0298, abs=DECK)
    assert ham.item() == pytest.approx(3.5298, abs=DECK)
    assert spam.ndim == 0  # one number: the mean over the batch
    # Parity with PyTorch on a mixed batch.
    labels = torch.tensor([1, 0, 1])
    mixed = nb.calc_loss_batch(ids, lengths, labels, model, "cpu")
    picked = torch.tensor([[-1.5, 2.0]] * 3)
    assert mixed.item() == pytest.approx(F.cross_entropy(picked, labels).item(), abs=PART)
    # The loader's loss is the mean of its batch losses: (0.0298 + 3.5298) / 2.
    pair = [(ids, lengths, torch.tensor([1, 1, 1])), (ids, lengths, torch.tensor([0, 0, 0]))]
    assert nb.calc_loss_loader(pair, model, "cpu") == pytest.approx(1.7798, abs=DECK)
    assert nb.calc_loss_loader(pair, model, "cpu", num_batches=1) == pytest.approx(0.0298, abs=DECK)
    # Deck 03's ten messages: 7 right -> 0.7, counted per message over batches of 3, 3, 3, 1.
    truth = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    guess = [1, 1, 0, 0, 0, 0, 0, 0, 1, 0]
    rows = []
    for n, (y, g) in enumerate(zip(truth, guess)):
        length = 1 + n % 3
        # The last real token is odd exactly when the guess is spam.
        rows.append(([2] * (length - 1) + [10 + 2 * n + g], y))
    loader = [batch(rows[i : i + 3]) for i in range(0, 10, 3)]
    assert nb.calc_accuracy_loader(loader, ParityJudge(), "cpu") == pytest.approx(0.7, abs=PART)
    first = nb.calc_accuracy_loader(loader, ParityJudge(), "cpu", num_batches=1)
    assert first == pytest.approx(2 / 3, abs=PART)


# ---------------------------------------------------------------- Part E


def test_confusion_matrix_deck() -> None:
    y_true = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    y_pred = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0, 1, 0])
    cm = nb.confusion_matrix(y_true, y_pred)
    assert cm.dtype == torch.long
    assert cm.tolist() == [[5, 1], [2, 2]]  # rows true, columns predicted
    assert nb.precision(cm) == pytest.approx(0.6667, abs=DECK)
    assert nb.recall(cm) == pytest.approx(0.5, abs=DECK)
    accuracy = cm.diagonal().sum().item() / cm.sum().item()
    assert accuracy == pytest.approx(0.7)
    # Always ham on the raw data: every spam missed, and nothing called spam at all.
    y_true = torch.tensor([0] * 4827 + [1] * 747)
    always_ham = nb.confusion_matrix(y_true, torch.zeros_like(y_true))
    assert always_ham.tolist() == [[4827, 0], [747, 0]]
    assert nb.recall(always_ham) == 0.0
    assert nb.precision(always_ham) == 0.0


def test_train_classifier_returns_five() -> None:
    torch.manual_seed(1851)
    model = nb.make_classifier(nb.GPTModel(TINY2))
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    texts = list(SMALL_IDS.values())
    train = [
        batch([(texts[0], 1), (texts[1], 0), (texts[2], 0)]),
        batch([(texts[2], 0), (texts[0], 1), (texts[1], 0)]),
        batch([(texts[1], 0), (texts[2], 0), (texts[0], 1)]),
        batch([(texts[0], 1), (texts[0], 1), (texts[2], 0)]),
    ]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    result = nb.train_classifier_simple(model, train, train[:1], optimizer, "cpu", 2, 2, 1)
    assert len(result) == 5
    train_losses, val_losses, train_accs, val_accs, examples_seen = result
    # 8 steps, evaluated at global steps 0, 2, 4, 6; accuracy once an epoch.
    assert len(train_losses) == len(val_losses) == 4
    assert len(train_accs) == len(val_accs) == 2
    assert examples_seen == 24  # 8 batches of 3 messages
    assert all(0.0 <= a <= 1.0 for a in train_accs + val_accs)
    assert train_losses[-1] < train_losses[0]
    for name, p in model.named_parameters():
        if name in frozen:
            assert torch.equal(p.detach(), frozen[name]), name
