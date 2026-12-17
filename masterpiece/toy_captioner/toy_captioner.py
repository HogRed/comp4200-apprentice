"""A toy image captioner: a whole vision + language project, small enough to train on a laptop.

Run it:   uv run python masterpiece/toy_captioner/toy_captioner.py
Test it:  uv run pytest masterpiece/toy_captioner

It draws coloured shapes on 32x32 images, writes a caption for each ("a red circle left of a blue
square"), and trains a small model to write those captions. The idea is ClipCap's (Mokady et al.,
2021, https://arxiv.org/abs/2111.09734) at toy size: an image encoder turns the picture into one
vector, the *prefix*, and a small causal transformer reads the prefix and then the caption, one
word at a time, predicting the next word.

Four seams are marked `# SEAM` for your project to replace: the data, the image encoder, the
language model, and the joining of the two.

Shapes in comments: B batch, T caption tokens, C channels (or embedding width), V vocabulary.
"""

import time

import torch
import torch.nn.functional as F
from torch import nn

VOCAB: list[str] = [
    "<pad>",
    "<start>",
    "<end>",
    "a",
    "red",
    "green",
    "blue",
    "circle",
    "square",
    "triangle",
    "left",
    "of",
]
WORD_TO_ID: dict[str, int] = {word: i for i, word in enumerate(VOCAB)}
PAD, START, END = 0, 1, 2
MAX_LEN = 10  # tokens per caption: <start>, up to 8 words, <end>, then <pad> to fill
IMAGE_SIZE = 32
EMB_DIM = 64

COLOURS: dict[str, int] = {"red": 0, "green": 1, "blue": 2}  # colour name -> RGB channel
SHAPES: tuple[str, ...] = ("circle", "square", "triangle")


# SEAM 1 · the data. Replace with your paper's images and text.
def shape_mask(shape: str, cx: int, cy: int) -> torch.Tensor:
    """Mark the pixels one shape covers.

    Args:
        shape: "circle" (radius 5), "square" (side 10) or "triangle" (base 10, height 10).
        cx: The centre's x, in pixel-corner units (pixel i spans x = i to i + 1).
        cy: The centre's y, in the same units.

    Returns:
        A (32, 32) bool tensor, True where the shape covers a pixel's centre.

    Why this works: each pixel is tested at its centre (i + 0.5, j + 0.5). Every shape fits in
    the 10-by-10 box from cx - 5 to cx + 5, so it covers columns cx - 5 to cx + 4 and no more,
    which is what keeps two shapes from touching.
    """
    centres = torch.arange(IMAGE_SIZE, dtype=torch.float32) + 0.5
    y, x = torch.meshgrid(centres, centres, indexing="ij")  # (32, 32) each: row, then column
    dx, dy = x - cx, y - cy
    if shape == "circle":
        return dx**2 + dy**2 <= 25.0
    if shape == "square":
        return (dx.abs() <= 5.0) & (dy.abs() <= 5.0)
    # Triangle: apex at the top (cy - 5), base along the bottom (cy + 5). At depth d below the
    # apex the triangle is d wide, so a pixel is inside when |dx| <= d / 2.
    depth = dy + 5.0
    return (depth >= 0.0) & (depth <= 10.0) & (dx.abs() <= depth / 2)


def encode_caption(words: list[str]) -> list[int]:
    """Turn a caption's words into MAX_LEN token ids: <start>, the words, <end>, then <pad>.

    Args:
        words: The caption, at most 8 words, each in VOCAB.

    Returns:
        MAX_LEN token ids.

    Why this works: the longest caption has 8 words, so <start>, 8 words and <end> fill exactly
    MAX_LEN = 10 slots; shorter captions are padded with <pad> (id 0), which the loss ignores.
    """
    ids = [START] + [WORD_TO_ID[w] for w in words] + [END]
    return ids + [PAD] * (MAX_LEN - len(ids))


def make_dataset(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw n images of coloured shapes on black, each with its caption.

    Args:
        n: How many images. Even indices hold one shape, odd indices two.
        seed: Seeds the random draws, so the same seed gives the same dataset.

    Returns:
        images: (n, 3, 32, 32) float32 in [0, 1].
        tokens: (n, MAX_LEN) long: <start>, the caption's words, <end>, then <pad> (0).

    Why this works: the caption is written from the same draws that placed the shapes, so every
    caption is true of its image. With two shapes, the left one's centre x is drawn from 6-11 and
    the right one's from 21-26: the left shape ends by column 15 and the right starts at column
    16 or later, so they never overlap and "left of" is always right.
    """
    gen = torch.Generator().manual_seed(seed)

    def draw(low: int, high: int) -> int:
        """Draw one whole number from low to high, both included, from this dataset's seed."""
        return int(torch.randint(low, high + 1, (1,), generator=gen))  # inclusive of high

    def draw_shape() -> tuple[str, str]:
        """Draw a colour and a shape, each uniformly."""
        colour = list(COLOURS)[draw(0, 2)]
        return colour, SHAPES[draw(0, 2)]

    images = torch.zeros(n, 3, IMAGE_SIZE, IMAGE_SIZE)
    tokens = torch.zeros(n, MAX_LEN, dtype=torch.long)
    for i in range(n):
        if i % 2 == 0:
            colour, shape = draw_shape()
            images[i, COLOURS[colour]][shape_mask(shape, draw(8, 24), draw(8, 24))] = 1.0
            words = ["a", colour, shape]
        else:
            (c1, s1), (c2, s2) = draw_shape(), draw_shape()
            images[i, COLOURS[c1]][shape_mask(s1, draw(6, 11), draw(8, 24))] = 1.0
            images[i, COLOURS[c2]][shape_mask(s2, draw(21, 26), draw(8, 24))] = 1.0
            words = ["a", c1, s1, "left", "of", "a", c2, s2]
        tokens[i] = torch.tensor(encode_caption(words))
    return images, tokens


class ToyCaptioner(nn.Module):
    """An image encoder that makes one prefix vector, and a causal transformer that reads on."""

    def __init__(self) -> None:
        super().__init__()
        # SEAM 2 · the image encoder. Replace with your paper's (a ViT, CLIP's encoder, ...).
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),  # (B, 16, 32, 32)
            nn.ReLU(),
            nn.MaxPool2d(2),  # (B, 16, 16, 16)
            nn.Conv2d(16, 32, 3, padding=1),  # (B, 32, 16, 16)
            nn.ReLU(),
            nn.MaxPool2d(2),  # (B, 32, 8, 8)
            nn.Flatten(),  # (B, 2048)
            nn.Linear(2048, EMB_DIM),  # (B, C): the prefix
        )
        # SEAM 3 · the language model. Replace with your own GPT from P9-P10.
        self.tok_emb = nn.Embedding(len(VOCAB), EMB_DIM)
        # nn.TransformerEncoder adds no positions, so we learn them: the prefix plus MAX_LEN tokens.
        self.pos_emb = nn.Embedding(1 + MAX_LEN, EMB_DIM)
        layer = nn.TransformerEncoderLayer(
            EMB_DIM,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.out_head = nn.Linear(EMB_DIM, len(VOCAB))

    def forward(self, images: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Score the next word at every position of [prefix, tokens].

        Args:
            images: (B, 3, 32, 32).
            tokens: (B, T) token ids, T <= MAX_LEN, starting with <start>.

        Returns:
            (B, 1 + T, V) logits: position j's row scores the word that follows position j.

        Why this works: the prefix sits where a word would, at position 0, so the transformer
        attends to the image the same way it attends to earlier words. The causal mask lets each
        position see only itself and what came before, so every position learns to predict the
        next word without seeing it.
        """
        # SEAM 4 · the joining. Here: the image becomes one prefix vector in front of the words.
        # A project might use several prefix vectors, cross-attention, or a shared embedding (CLIP).
        prefix = self.encoder(images).unsqueeze(1)  # (B, 1, C)
        x = torch.cat([prefix, self.tok_emb(tokens)], dim=1)  # (B, 1 + T, C)
        length = x.shape[1]
        x = x + self.pos_emb(torch.arange(length, device=x.device))  # (B, 1 + T, C)
        mask = nn.Transformer.generate_square_subsequent_mask(length, device=x.device)
        x = self.blocks(x, mask=mask, is_causal=True)  # (B, 1 + T, C)
        return self.out_head(x)  # (B, 1 + T, V)


def build_model() -> nn.Module:
    """Make a fresh, untrained captioner.

    Returns:
        A ToyCaptioner with random weights.

    Why this works: callers (the test, main, your own code) ask for a model by this one name, so
    when you replace the model at seams 2-4 nothing that calls it has to change.
    """
    return ToyCaptioner()


def train(model: nn.Module, images: torch.Tensor, tokens: torch.Tensor, epochs: int) -> list[float]:
    """Train the captioner with AdamW (lr 1e-3), batch 64, the loss ignoring <pad>.

    Args:
        model: From build_model().
        images: (N, 3, 32, 32).
        tokens: (N, MAX_LEN), as make_dataset returns them.
        epochs: Passes over the data.

    Returns:
        The mean training loss of each epoch.

    Why this works: the model reads [prefix, <start>, w1, ..., w8] and at position j predicts
    token j of the caption. Position 0 (the prefix alone) would always predict <start>, so the
    loss skips it; <pad> targets are skipped with ignore_index, so the model is graded only on
    real words and on <end>.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(images))
        total, batches = 0.0, 0
        for start in range(0, len(images), 64):
            idx = order[start : start + 64]
            x, y = images[idx], tokens[idx]  # (B, 3, 32, 32), (B, T) with T = MAX_LEN
            logits = model(x, y[:, :-1])  # (B, T, V): positions 0..T-1 predict tokens 0..T-1
            loss = F.cross_entropy(
                logits[:, 1:].flatten(0, 1),  # (B * (T - 1), V)
                y[:, 1:].flatten(),  # (B * (T - 1),)
                ignore_index=PAD,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, batches = total + loss.item(), batches + 1
        losses.append(total / batches)
    return losses


@torch.no_grad()
def caption(model: nn.Module, image: torch.Tensor) -> str:
    """Write a caption for one image, greedily: always the highest-scoring next word.

    Args:
        model: A captioner.
        image: (3, 32, 32).

    Returns:
        The caption's words joined by spaces, with no <start>, <end> or <pad>.

    Why this works: the model was trained to predict the next word from the prefix and the words
    so far, so feeding back its own best guess one word at a time writes a caption. It stops at
    <end>, or at MAX_LEN tokens, so the sequence never outgrows the 1 + MAX_LEN learned positions.
    """
    model.eval()
    seq = torch.tensor([[START]])  # (1, T)
    words: list[str] = []
    while seq.shape[1] < MAX_LEN:
        logits = model(image.unsqueeze(0), seq)  # (1, 1 + T, V)
        next_id = int(logits[0, -1].argmax())
        if next_id in (END, PAD, START):
            break
        words.append(VOCAB[next_id])
        seq = torch.cat([seq, torch.tensor([[next_id]])], dim=1)
    return " ".join(words)


def main() -> None:
    """Train on 4,000 images, then report exact-match accuracy on 500 new ones.

    Why this works: the test images use a different seed (1852) from the training images (1851),
    so they are new draws the model has not seen, and an exact match means every word is right.
    """
    torch.manual_seed(1851)
    train_images, train_tokens = make_dataset(4000, seed=1851)
    test_images, test_tokens = make_dataset(500, seed=1852)
    model = build_model()
    began = time.perf_counter()
    losses = train(model, train_images, train_tokens, epochs=5)
    train_seconds = time.perf_counter() - began
    for epoch, loss in enumerate(losses, start=1):
        print(f"epoch {epoch}: loss {loss:.4f}")
    truths = [
        " ".join(VOCAB[i] for i in row.tolist() if i not in (PAD, START, END))
        for row in test_tokens
    ]
    guesses = [caption(model, image) for image in test_images]
    correct = sum(g == t for g, t in zip(guesses, truths))
    print(f"exact-match accuracy on {len(truths)} test images: {correct / len(truths):.3f}")
    print(f"training took {train_seconds:.0f} s")
    for guess, truth in list(zip(guesses, truths))[:5]:
        print(f"  wrote: {guess!r:45} true: {truth!r}")


if __name__ == "__main__":
    main()
