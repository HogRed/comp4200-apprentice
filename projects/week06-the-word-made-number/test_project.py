"""Public tests for week 6. Run: uv run pytest projects/week06-the-word-made-number"""

import sys

import pytest
import torch
from torch import nn

from atelier.nbimport import load_exports, project_notebook

nb = load_exports(project_notebook(__file__))

# GPT-2's single bytes are reordered: printable bytes other than space first, in byte order,
# then the rest. Byte GPT2_BYTE_ORDER[i] has id i (so "!" is 0 and the space is 220).
GPT2_BYTE_ORDER = [b for b in range(256) if chr(b).isprintable() and chr(b) != " "]
GPT2_BYTE_ORDER += [b for b in range(256) if b not in GPT2_BYTE_ORDER]

# The 95 merged entries of GPT-2's table that the three sentences below form while encoding,
# copied from the full table with their ranks. Encoding consults only entries it forms, so this
# subset encodes these sentences exactly as the full table does.
GPT2_MERGED: dict[bytes, int] = {
    b" t": 256,
    b" a": 257,
    b"he": 258,
    b"re": 260,
    b"on": 261,
    b" the": 262,
    b"er": 263,
    b" s": 264,
    b" o": 267,
    b"en": 268,
    b"it": 270,
    b"an": 272,
    b"es": 274,
    b"ou": 280,
    b"ar": 283,
    b" of": 286,
    b" d": 288,
    b"ic": 291,
    b"om": 296,
    b"ll": 297,
    b"ent": 298,
    b" l": 300,
    b" T": 309,
    b" I": 314,
    b"et": 316,
    b"ow": 322,
    b" C": 327,
    b"ac": 330,
    b" y": 331,
    b" st": 336,
    b"'s": 338,
    b"ir": 343,
    b" you": 345,
    b" 1": 352,
    b"ke": 365,
    b"em": 368,
    b" at": 379,
    b" The": 383,
    b"and": 392,
    b" G": 402,
    b"un": 403,
    b"op": 404,
    b" L": 406,
    b"el": 417,
    b"oc": 420,
    b"ard": 446,
    b"\xe2\x80": 447,
    b"ome": 462,
    b" do": 466,
    b"ap": 499,
    b"ike": 522,
    b" In": 554,
    b"ace": 558,
    b"au": 559,
    b" te": 573,
    b" like": 588,
    b"ks": 591,
    b"own": 593,
    b" Ch": 609,
    b" some": 617,
    b"ond": 623,
    b"ell": 695,
    b"ock": 735,
    b"ier": 959,
    b"\xe2\x80\x94": 960,
    b"ement": 972,
    b" ter": 1059,
    b" 18": 1248,
    b" es": 1658,
    b"aces": 2114,
    b" stop": 2245,
    b"de": 2934,
    b"unk": 2954,
    b"icks": 3378,
    b"nown": 3408,
    b"Pl": 3646,
    b" esc": 3671,
    b" sun": 4252,
    b"51": 4349,
    b" La": 4689,
    b" terr": 8812,
    b" tea": 8887,
    b" stops": 9911,
    b"ello": 11109,
    b"aux": 14644,
    b"Hello": 15496,
    b"lit": 18250,
    b"Ma": 21467,
    b" Gir": 23837,
    b"onds": 24764,
    b"Place": 27271,
    b"tre": 33945,
    b"unknown": 34680,
    b"\xc3\xae": 34803,
    b" ticks": 36066,
}

GPT2_RANKS = {bytes([b]): i for i, b in enumerate(GPT2_BYTE_ORDER)} | GPT2_MERGED
SPECIAL = {"<|endoftext|>": 50256}

# The three sentences and their ids from tiktoken 0.14.0's "gpt2" encoding.
SENTENCES = {
    "Hello, do you like tea? In the sunlit terraces of someunknownPlace.": [
        15496, 11, 466, 345, 588, 8887, 30, 554, 262, 4252, 18250, 8812, 2114, 286, 617, 34680,
        27271, 13,
    ],
    "Maître Girardet's atelier, La Chaux-de-Fonds, 1851.": [
        21467, 34803, 33945, 23837, 446, 316, 338, 379, 417, 959, 11, 4689, 609, 14644, 12, 2934,
        12, 37, 24764, 11, 1248, 4349, 13,
    ],
    "  The escapement ticks—“tock”—\n\nand stops.  ": [
        220, 383, 3671, 499, 972, 36066, 960, 447, 250, 83, 735, 447, 251, 960, 198, 198, 392,
        9911, 13, 220, 220,
    ],
}  # fmt: skip

# Deck 02's worked example: three merges on "low low lower newest".
DECK_TEXT = "low low lower newest"
DECK_TABLE = {bytes([i]): i for i in range(256)} | {b"lo": 256, b"low": 257, b" low": 258}
DECK_IDS = [257, 258, 258, 101, 114, 32, 110, 101, 119, 101, 115, 116]

# Deck 03's worked examples: the first ten GPT-2 ids of the story's opening sentence, and the
# 4 x 3 table.
FIRST_TEN = [464, 1748, 286, 20552, 7363, 379, 262, 7421, 886, 286]
W = torch.tensor([[1.0, 0, 2], [0, 1, 1], [3, 1, 0], [2, 2, 2]])  # (V, C)


def test_pretokenize_splits_like_gpt2() -> None:
    text = "I'm sure they'll say it's 1851!  Two spaces."
    assert nb.pretokenize(text) == [
        "I", "'m", " sure", " they", "'ll", " say", " it", "'s", " 1851", "!", " ", " Two",
        " spaces", ".",
    ]  # fmt: skip
    assert nb.pretokenize("") == []


def test_count_pairs_on_deck_example() -> None:
    counts = nb.count_pairs(nb.chunk_counts(DECK_TEXT))
    assert list(counts.items()) == [
        ((b"l", b"o"), 3),
        ((b"o", b"w"), 3),
        ((b" ", b"l"), 2),
        ((b"w", b"e"), 2),
        ((b"e", b"r"), 1),
        ((b" ", b"n"), 1),
        ((b"n", b"e"), 1),
        ((b"e", b"w"), 1),
        ((b"e", b"s"), 1),
        ((b"s", b"t"), 1),
    ]


def test_merge_pair_merges_left_to_right_without_overlap() -> None:
    words = {(b"a", b"a", b"a"): 2}
    assert nb.merge_pair(words, (b"a", b"a")) == {(b"aa", b"a"): 2}
    assert words == {(b"a", b"a", b"a"): 2}


def test_train_bpe_first_three_merges() -> None:
    assert nb.train_bpe(DECK_TEXT, 259) == DECK_TABLE


def test_train_bpe_rejects_small_vocab() -> None:
    with pytest.raises(ValueError):
        nb.train_bpe(DECK_TEXT, 255)


def test_encode_chunk_lower() -> None:
    assert nb.encode_chunk(b"lower", DECK_TABLE) == [257, 101, 114]
    assert nb.encode(DECK_TEXT, DECK_TABLE) == DECK_IDS
    assert nb.decode(DECK_IDS, DECK_TABLE) == DECK_TEXT


def test_gpt2_parity_on_three_sentences() -> None:
    for text, ids in SENTENCES.items():
        assert nb.encode(text, GPT2_RANKS) == ids, text
        assert nb.decode(ids, GPT2_RANKS) == text


def test_special_token_is_one_id() -> None:
    ids = nb.encode("a<|endoftext|>b", GPT2_RANKS, special=SPECIAL)
    assert ids == [64, 50256, 65]
    assert nb.decode(ids, GPT2_RANKS, special=SPECIAL) == "a<|endoftext|>b"


def test_exports_load_without_tiktoken(monkeypatch: pytest.MonkeyPatch) -> None:
    # The cells tagged export must work where tiktoken can't be imported.
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    fresh = load_exports(project_notebook(__file__))
    assert fresh.encode(DECK_TEXT, DECK_TABLE) == DECK_IDS


def test_token_windows_deck_example() -> None:
    windows = nb.TokenWindows(FIRST_TEN, context=4, stride=2)
    assert len(windows) == 3
    expected = [
        ([464, 1748, 286, 20552], [1748, 286, 20552, 7363]),
        ([286, 20552, 7363, 379], [20552, 7363, 379, 262]),
        ([7363, 379, 262, 7421], [379, 262, 7421, 886]),
    ]
    for i, (x_expected, y_expected) in enumerate(expected):
        x, y = windows[i]
        assert x.dtype == torch.int64 and y.dtype == torch.int64
        assert x.tolist() == x_expected
        assert y.tolist() == y_expected


def test_make_loader_shapes() -> None:
    loader = nb.make_loader(list(range(100)), context=8, stride=4, batch_size=5)
    assert len(loader) == 4  # 23 windows, the last 3 dropped
    for x, y in loader:
        assert x.shape == (5, 8)
        assert y.shape == (5, 8)


def test_embed_one_hot_matches_row_lookup() -> None:
    out = nb.embed_one_hot(torch.tensor([2, 0, 2]), W)
    assert torch.equal(out, torch.tensor([[3.0, 1, 0], [1, 0, 2], [3, 1, 0]]))


def test_token_position_embedding_shape_and_parity() -> None:
    torch.manual_seed(0)
    module = nb.TokenPositionEmbedding(vocab_size=50, context=8, dim=4)
    ids = torch.randint(0, 50, (2, 5))  # (B, T)
    out = module(ids)
    assert out.shape == (2, 5, 4)  # (B, T, C)

    tokens, positions = nn.Embedding(50, 4), nn.Embedding(8, 4)
    with torch.no_grad():
        tokens.weight.copy_(module.token_weight)
        positions.weight.copy_(module.position_weight)
    expected = tokens(ids) + positions(torch.arange(5))
    assert torch.allclose(out, expected)

    with pytest.raises(ValueError):
        module(torch.zeros(1, 9, dtype=torch.int64))
