# The toy captioner

A whole vision + language project, small enough to train on a laptop's CPU. It is here so you
start your Masterpiece from something that works end to end, and then replace it one part at a
time.

```
uv run pytest masterpiece/toy_captioner                      # three checks
uv run python masterpiece/toy_captioner/toy_captioner.py     # train, then caption 500 new images
```

Measured 2026-12-13 on a plugged-in laptop CPU: the three checks took 4.6 s (pytest's own count);
training alone (the 5 epochs, the script's "training took" line) took 11 s; the whole script, from
the command to the last caption printed, took 19 s.

## What it does

It draws 32×32 images of coloured shapes on black (a red, green or blue circle, square or
triangle; one shape or two) and writes a caption for each: "a red circle", or "a green triangle
left of a blue square". It trains on 4,000 images for 5 epochs, then captions 500 images it has
never seen. A caption counts as right only if every word matches. Measured 2026-12-13, it got
96.6% of them (483 of 500) exactly right.

## How it works

This is the idea of ClipCap (Mokady et al., 2021, in [`PAPERS.md`](../PAPERS.md)) at toy size.
ClipCap maps a frozen CLIP image embedding to several prefix vectors; the toy trains a small CNN
from scratch and makes one prefix.

1. A small convolutional network turns the image into one vector of 64 numbers, the **prefix**.
   64 is also the width of each word embedding, so the prefix has the right shape to stand in a
   word's slot.
2. The prefix goes in front of the caption's word embeddings, as if it were the first word:
   `[prefix, <start>, a, red, circle]`.
3. A two-layer causal transformer (each position sees only itself and what came before) reads
   that sequence, and each position predicts the next word.
4. To caption a new image, it starts from `[prefix, <start>]` and adds the highest-scoring word
   until it writes `<end>` or the sequence reaches 10 tokens.

For "a red circle", here is what each position is trained to predict. Each arrow is one
next-word prediction, scored with cross-entropy:

| Position | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Reads | prefix | `<start>` | a | red | circle |
| Predicts | (not graded: it would always say `<start>`) | a | red | circle | `<end>` |

The `<pad>` slots after `<end>` are not graded either.

The shapes, for that one caption (a batch of B images adds B in front of each):

```
image (3, 32, 32)
  → conv → (16, 32, 32) → pool → (16, 16, 16) → conv → (32, 16, 16) → pool → (32, 8, 8)
  → flatten → (2048) → linear → prefix (64)
words <start> a red circle → word embeddings (4, 64)
prefix in front:  (1 + 4, 64) = (5, 64)  + position embeddings (5, 64)
  → 2 causal transformer layers → (5, 64)
  → linear → (5, 12): 5 rows of scores over the 12-word vocabulary
targets:   —   a   red   circle   <end>
```

Everything here is a PyTorch library module (`nn.Conv2d`, `nn.TransformerEncoder`,
`torch.optim.AdamW`). In your Masterpiece, the core of your paper's method is yours to build by
hand.

## The four seams

The code marks four places, `# SEAM 1` to `# SEAM 4`, where a project replaces the toy's part
with its own.

| Seam | In the toy | What a project might put there |
|---|---|---|
| 1 · The data | `make_dataset`: shapes drawn on the fly | Real photos with captions, questions and answers, or a richer synthetic set |
| 2 · The image encoder | `ToyCaptioner.encoder`: two convolution layers and a linear layer | A frozen pretrained encoder, a Vision Transformer, CLIP's image encoder |
| 3 · The language model | `tok_emb` (word embeddings), `pos_emb` (position embeddings), `blocks` (the two transformer layers), `out_head` (scores every vocabulary word) | Your own GPT from P9-P10, or GPT-2's weights loaded into it (week 11) |
| 4 · The joining | `ToyCaptioner.forward`: one prefix vector in front of the words | Several prefix vectors, cross-attention from words to image features, or a shared embedding space as in CLIP |

Terms in the last column: **frozen** means loaded pretrained and not trained (see
[`PAPERS.md`](../PAPERS.md)). A **Vision Transformer** is a transformer that reads an image cut
into patches. In **cross-attention**, the word positions attend to image vectors kept outside the
sequence, instead of placing them in it. In a **shared embedding space** (CLIP), the image and
the caption are each turned into a vector, trained so that matching pairs point the same way.
