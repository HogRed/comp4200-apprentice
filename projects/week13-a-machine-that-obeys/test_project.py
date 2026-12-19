"""Public tests for week 13. Run: uv run pytest projects/week13-a-machine-that-obeys"""

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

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
PAD = 49  # the end-of-text and padding id for every batch fed to TINY2 (its vocabulary is 0-49)
E = 50256  # GPT-2's end-of-text, the default pad
X = -100  # the ignore index

DECK = 1e-4  # against the decks' 4-decimal values
PART = 1e-6  # a part against its PyTorch twin

PREAMBLE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request."
)
# Deck 01's two entries, data[50] (with an input) and data[999] (without one).
SPELLING = {
    "instruction": "Identify the correct spelling of the following word.",
    "input": "Ocassion",
    "output": "The correct spelling is 'Occasion.'",
}
ANTONYM = {
    "instruction": "What is an antonym of 'complicated'?",
    "input": "",
    "output": "An antonym of 'complicated' is 'simple'.",
}
SPELLING_TEXT = (
    PREAMBLE + "\n\n### Instruction:\nIdentify the correct spelling of the following word."
    "\n\n### Input:\nOcassion"
)
ANTONYM_TEXT = PREAMBLE + "\n\n### Instruction:\nWhat is an antonym of 'complicated'?"
RESPONSE = "\n\n### Response:\n"


def generator(seed: int = 1851) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


class StubTokenizer:
    """Stands in for GPT-2's tokenizer offline: fixed strings map to fixed ids below 49.

    encode looks a whole string up in the table; decode writes each id as a piece of text, so a
    test can read back which ids an answer holds.
    """

    def __init__(self, table: dict[str, list[int]], pieces: dict[int, str] | None = None) -> None:
        self.table = table
        self.pieces = pieces or {}

    def encode(self, text: str, allowed_special: object = None) -> list[int]:
        return list(self.table[text])

    def decode(self, ids: list[int]) -> str:
        return "".join(self.pieces.get(i, f"<{i}>") for i in ids)


class FixedRows(nn.Module):
    """Returns a fixed (B, T, V) logits tensor whatever ids it is given."""

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("logits", logits)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.logits


class ScriptedWriter(nn.Module):
    """Writes a fixed answer after a prompt of known length, then end-of-text (49) forever.

    At each call its last position scores one token: the script's next one, counted from the
    end of the prompt.
    """

    def __init__(self, prompt_len: int, script: list[int], vocab: int = 50) -> None:
        super().__init__()
        self.prompt_len, self.script, self.vocab = prompt_len, script, vocab
        self.pos_emb = nn.Embedding(64, 1)  # chat reads the context size from its rows

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        written = T - self.prompt_len  # tokens already written after the prompt
        token = self.script[written] if written < len(self.script) else PAD
        logits = torch.zeros(B, T, self.vocab)
        logits[:, :, token] = 10.0
        return logits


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


def pocket_gpt2(seed: int = 1851) -> nn.Module:
    """TINY2 with random GPT-2-shaped weights loaded by your loader: the head tied."""
    torch.manual_seed(seed)
    model = nb.GPTModel(TINY2).eval()
    nb.load_weights_into_gpt(model, fake_gpt2(TINY2, seed))
    return model


def hand_lora_count(C: int, V: int, n_layers: int, r: int) -> int:
    """Deck 03's sum: r * (in + out) for every linear layer, the head included."""
    attention = 4 * r * (C + C)  # query, key, value and output projections, each C -> C
    feed_forward = r * (C + 4 * C) + r * (4 * C + C)  # C -> 4C and 4C -> C
    return n_layers * (attention + feed_forward) + r * (C + V)  # the head, C -> V


def randomize_b(model: nn.Module, seed: int = 7) -> None:
    """Every B to seeded random values (at B = 0 any merge or reload looks right)."""
    g = generator(seed)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nb.LoRALayer):
                module.B.copy_(0.5 * torch.randn(module.B.shape, generator=g))


# ---------------------------------------------------------------- Part A


def test_p11_ready() -> None:
    # Not scored in P13: checks the pasted P11 code (grading.md).
    torch.manual_seed(1851)
    model = nb.GPTModel(TINY2).eval()
    params = fake_gpt2(TINY2)
    nb.load_weights_into_gpt(model, params)
    idx = torch.randint(0, 50, (3, 6), generator=generator())  # (B, T)
    with torch.no_grad():
        logits = model(idx)
        assert logits.shape == (3, 6, 50)  # (B, T, V)
        assert torch.allclose(logits, gpt2_forward(params, TINY2, idx), atol=1e-5)
    assert model.out_head.weight is model.tok_emb.weight  # tied, as GPT-2
    assert nb.count_trainable(model) == nb.count_parameters(model)  # the tied weight once
    greedy = nb.generate(model, idx[:1, :3], 3, 8)
    assert torch.equal(greedy, nb.generate_text_simple(model, idx[:1, :3], 3, 8))


# ---------------------------------------------------------------- Part B


def test_format_input_deck() -> None:
    assert nb.format_input(SPELLING) == SPELLING_TEXT
    assert nb.format_input(ANTONYM) == ANTONYM_TEXT  # no "### Input:" for an empty input
    assert "### Response:" not in nb.format_input(SPELLING)


def test_drop_repeated_prompts_keeps_first() -> None:
    a = {"instruction": "Name a colour.", "input": "", "output": "Blue."}
    a_again = {"instruction": "Name a colour.", "input": "", "output": "Red."}  # same prompt
    b = {"instruction": "Spell it.", "input": "cat", "output": "c-a-t"}
    b_other = {"instruction": "Spell it.", "input": "dog", "output": "d-o-g"}  # new input
    data = [a, b, a_again, b_other, dict(b)]
    kept = nb.drop_repeated_prompts(data)
    assert kept == [a, b, b_other]  # first copies, in order; a different input is kept
    assert kept[0]["output"] == "Blue."  # the first copy's answer, not the later one
    assert len(data) == 5  # the input list is left as it was


def test_split_order() -> None:
    data = [{"instruction": f"task {i}", "input": "", "output": str(i)} for i in range(1075)]
    train, val, test = nb.split_instructions(data)
    assert (len(train), len(val), len(test)) == (913, 55, 107)
    assert train == data[:913]  # file order, no shuffle
    assert test == data[913:1020]  # int(0.10 * 1075) = 107, right after training
    assert val == data[1020:]  # the rest, 55
    small = nb.split_instructions(data[:20], train_frac=0.5, test_frac=0.25)
    assert small == (data[:10], data[15:20], data[10:15])


def test_dataset_prompt_len() -> None:
    table = {
        SPELLING_TEXT + RESPONSE: [1, 2, 3, 4],
        SPELLING["output"]: [5, 6],
        ANTONYM_TEXT + RESPONSE: [7, 8, 9],
        ANTONYM["output"]: [10, 11, 12],
    }
    data = nb.InstructionDataset([SPELLING, ANTONYM], StubTokenizer(table))
    assert len(data) == 2
    assert data[0] == ([1, 2, 3, 4, 5, 6], 4)  # prompt ids, then answer ids; no end-of-text
    ids, prompt_len = data[1]
    assert ids == [7, 8, 9, 10, 11, 12] and prompt_len == 3
    assert isinstance(prompt_len, int) and all(isinstance(i, int) for i in ids)


# ---------------------------------------------------------------- Part C

THREE = [([0, 1, 2, 3, 4], 3), ([5, 6], 1), ([7, 8, 9], 2)]  # (ids, prompt length)


def test_collate_deck() -> None:
    inputs, targets = nb.custom_collate_fn(THREE)
    assert inputs.dtype == targets.dtype == torch.long
    assert inputs.tolist() == [[0, 1, 2, 3, 4], [5, 6, E, E, E], [7, 8, 9, E, E]]
    assert targets.tolist() == [[1, 2, 3, 4, E], [6, E, X, X, X], [8, 9, E, X, X]]
    # The second batch pads to its own longest item, so it is narrower.
    inputs, targets = nb.custom_collate_fn([([10, 11], 1), ([12], 1)])
    assert inputs.tolist() == [[10, 11], [12, E]]
    assert targets.tolist() == [[11, E], [E, X]]
    # A small vocabulary's pad, and the device the batch is made on.
    inputs, targets = nb.custom_collate_fn(THREE, pad_token_id=PAD, device="cpu")
    assert inputs.device.type == targets.device.type == "cpu"
    assert inputs.tolist()[1] == [5, 6, PAD, PAD, PAD] and targets.tolist()[1] == [6, PAD, X, X, X]
    # allowed_max_length cuts each item first: every row still ends in its kept end-of-text.
    inputs, targets = nb.custom_collate_fn(THREE, allowed_max_length=3)
    assert inputs.tolist() == [[0, 1, 2], [5, 6, E], [7, 8, 9]]
    assert targets.tolist() == [[1, 2, E], [6, E, X], [8, 9, E]]


def test_collate_prompt_mask_deck() -> None:
    _, targets = nb.custom_collate_fn(THREE, mask_prompt=True)
    assert targets.tolist() == [[X, X, 3, 4, E], [6, E, X, X, X], [X, 9, E, X, X]]
    _, unmasked = nb.custom_collate_fn(THREE)  # mask_prompt defaults to False
    assert unmasked.tolist()[0] == [1, 2, 3, 4, E]


def test_ignore_index_deck() -> None:
    rows = torch.tensor([[[-1.0, 1.0], [-0.5, 1.5], [-0.5, 1.5]]])  # (B, T, V) = (1, 3, 2)
    ids = torch.zeros(1, 3, dtype=torch.long)
    model = FixedRows(rows)
    three = nb.calc_loss_batch(ids, torch.tensor([[0, 1, 1]]), model, "cpu")
    hidden = nb.calc_loss_batch(ids, torch.tensor([[0, 1, X]]), model, "cpu")
    two = nb.calc_loss_batch(ids[:, :2], torch.tensor([[0, 1]]), FixedRows(rows[:, :2]), "cpu")
    assert two.ndim == 0  # one number
    assert two.item() == pytest.approx(1.1269, abs=DECK)  # (2.1269 + 0.1269) / 2
    assert three.item() == pytest.approx(0.7936, abs=DECK)  # the third row counts
    assert hidden.item() == pytest.approx(1.1269, abs=DECK)  # the mean is over kept rows only
    # Parity with PyTorch on random logits, a fifth of the targets hidden.
    logits = torch.randn(3, 6, 11, generator=generator())  # (B, T, V)
    targets = torch.randint(0, 11, (3, 6), generator=generator(2))
    targets[torch.rand(3, 6, generator=generator(3)) < 0.2] = X
    mine = nb.calc_loss_batch(
        torch.zeros(3, 6, dtype=torch.long), targets, FixedRows(logits), "cpu"
    )
    theirs = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)
    assert mine.item() == pytest.approx(theirs.item(), abs=PART)


# ---------------------------------------------------------------- Part E


def test_lora_layer_deck() -> None:
    linear = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))  # (out, in)
    layer = nb.LinearWithLoRA(linear, rank=1, alpha=2)
    assert layer.linear is linear
    assert layer.lora.A.shape == (2, 1) and layer.lora.B.shape == (1, 2)  # (in, r), (r, out)
    assert torch.equal(layer.lora.B, torch.zeros(1, 2))
    x = torch.tensor([1.0, 2.0])
    with torch.no_grad():
        layer.lora.A.copy_(torch.tensor([[1.0], [1.0]]))
        assert layer(x).tolist() == pytest.approx([5.0, 11.0], abs=DECK)  # the base layer's
        layer.lora.B.copy_(torch.tensor([[0.5, -0.5]]))
        assert layer(x).tolist() == pytest.approx([8.0, 8.0], abs=DECK)
        assert layer.lora(x).tolist() == pytest.approx([3.0, -3.0], abs=DECK)  # (2/1)·[1.5, -1.5]
    alone = nb.LoRALayer(2, 2, 1, 2)
    with torch.no_grad():
        alone.A.copy_(torch.tensor([[1.0], [1.0]]))
        alone.B.copy_(torch.tensor([[0.5, -0.5]]))
        assert alone(x).tolist() == pytest.approx([3.0, -3.0], abs=DECK)


def test_lora_on_linear_device() -> None:
    # The adapter is made where the wrapped weight lives, in its dtype: on Colab that is cuda.
    # Two stand-ins a CPU can run: a float64 layer, and one on PyTorch's shape-only meta device.
    for linear in (nn.Linear(3, 4, dtype=torch.float64), nn.Linear(3, 4, device="meta")):
        layer = nb.LinearWithLoRA(linear, rank=2, alpha=4)
        for tensor in (layer.lora.A, layer.lora.B):
            assert tensor.device == linear.weight.device
            assert tensor.dtype == linear.weight.dtype
    x = torch.ones(2, 3, dtype=torch.float64)
    assert nb.LinearWithLoRA(nn.Linear(3, 4, dtype=torch.float64), 2, 4)(x).dtype == torch.float64


def test_lora_init_equals_base() -> None:
    model = pocket_gpt2()
    idx = torch.randint(0, 49, (2, 7), generator=generator())  # (B, T)
    with torch.no_grad():
        base = model(idx)
    torch.manual_seed(1851)
    assert nb.freeze_and_add_lora(model, rank=2, alpha=4) is model
    with torch.no_grad():
        assert torch.equal(model(idx), base)  # B = 0: exactly the base model at the start
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(name.endswith((".lora.A", ".lora.B")) for name in trainable)
    assert len(trainable) == 2 * (2 * 6 + 1)  # 6 linears a block, 2 blocks, and the head
    assert nb.count_trainable(model) == hand_lora_count(8, 50, 2, 2) == 692
    # Every linear layer is wrapped, the tied head included, and the shared weight stays put.
    wrapped = [m for m in model.modules() if isinstance(m, nb.LinearWithLoRA)]
    assert len(wrapped) == 13
    assert all(isinstance(m.linear, nn.Linear) for m in wrapped)
    assert model.tok_emb.weight is model.out_head.linear.weight
    assert not model.tok_emb.weight.requires_grad


def test_merge_matches_wrapped() -> None:
    model = pocket_gpt2()
    torch.manual_seed(1851)
    nb.freeze_and_add_lora(model, rank=2, alpha=4)
    randomize_b(model)
    idx = torch.randint(0, 49, (2, 7), generator=generator())
    bias = model.trf_blocks[0].att.W_query.linear.bias.detach().clone()
    with torch.no_grad():
        wrapped = model(idx)
        merged_model = nb.merge_lora(model)
        merged = merged_model(idx)
    assert not torch.equal(wrapped, pocket_gpt2()(idx))  # the random B changed the output
    assert torch.allclose(merged, wrapped, atol=1e-5)
    assert not any(isinstance(m, nb.LinearWithLoRA) for m in merged_model.modules())
    query = merged_model.trf_blocks[0].att.W_query
    assert type(query) is nn.Linear and torch.equal(query.bias, bias)  # bias kept


def test_extract_response_cuts_prompt() -> None:
    entry = {"instruction": "Name the capital of France.", "input": "", "output": "Paris."}
    prompt = nb.format_input(entry) + RESPONSE
    pieces = {1: "Below", 2: " is", 3: " a prompt", 20: " Paris", 21: "."}
    tokenizer = StubTokenizer({prompt: [1, 2, 3]}, pieces)
    writer = ScriptedWriter(prompt_len=3, script=[20, 21])  # then 49, end-of-text
    answer = nb.extract_response(writer, tokenizer, entry, "cpu", 10, 64, eos_id=PAD)
    assert answer == "Paris."  # no prompt, no end-of-text, outer spaces stripped
    # A model that stops at once answers with nothing at all.
    silent = ScriptedWriter(prompt_len=3, script=[])
    assert nb.extract_response(silent, tokenizer, entry, "cpu", 10, 64, eos_id=PAD) == ""
    # max_new_tokens caps the answer: one token, then no room for the rest.
    assert nb.extract_response(writer, tokenizer, entry, "cpu", 1, 64, eos_id=PAD) == "Paris"
    # chat formats the instruction the same way and reads the context size from pos_emb.
    reply = nb.chat(writer, tokenizer, "Name the capital of France.", max_new_tokens=10, eos_id=PAD)
    assert reply == "Paris."
