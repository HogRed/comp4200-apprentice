# Stage 2 · Captioning photos: the guide

Stage 1 taught your team's GPT to read a prefix and write "a red circle". Stage 2 does the same
with real photographs. Three parts, one per lead:

- **Lens.** Your week 14 ViT, grown to the size of OpenAI's CLIP ViT-B/32 image encoder, gets
  OpenAI's published weights through a loader you write. It turns each photo into one vector of
  512 numbers. You prove it right with a parity number.
- **Join.** A mapper turns that vector into K = 10 word-sized vectors, the **prefix**, placed in
  front of the caption, and GPT-2 124M (the weights you loaded into your own GPT in week 11,
  with week 13's LoRA) learns to read it. This is the method of ClipCap (Mokady, Hertz & Bermano 2021, §3.1), the Masterpiece's paper.
- **Judge.** BLEU-4, which you write by hand, and CIDEr-D, which is given, score the captions on
  500 test photos against two baselines.

Each new mechanism below is taught the way the course teaches every mechanism: in plain words,
then a tiny example you can check by hand, then the math, then where the code goes, then a parity
check. Each has a diagram drawn with the example's own numbers.

**About the numbers.** Measured numbers here come from the course's own runs of a working
solution, and each says which run: the full run on a Colab T4 (1,250 training steps,
2026-12-23), or a shorter run on a laptop CPU (300 steps, 2026-12-21).

## What is in this folder

| File | What it is |
|---|---|
| `README.md` | This guide. |
| `data.py` | **Given.** Downloads, the fixed split, captions, CLIP's image preprocessing, `embed_all`. Copy into `src/captioner/` unchanged. |
| `score.py` | **Given.** CIDEr-D and the official BLEU-4 the grader uses. Copy into `src/captioner/` unchanged. |
| `split_val2017.json` | The fixed split of COCO's 5,000 val2017 photos: 4,000 train, 500 validation, 500 test. |
| `tiny_clip_reference.pt` | Random weights in OpenAI's names for a tiny ViT, an input batch, and the output OpenAI's own code gives. For the offline parity check. |
| `expected_vectors.pt` | The four kit images and the 512-number vectors OpenAI's code gives for them with the real weights. For the full parity check. |
| `kit_images/` | Those four images: three drawn shapes and one noise image (no photos, so no licence question). |
| `test_kit.py` | The public checks. Copy into `checks/` with `tiny_clip_reference.pt`. |
| `figures/` | The diagrams in this guide. |

## The order of work

1. **Set up the team repo** from `../template/` (its README lists the first-day steps).
2. **Lens:** QuickGELU, the bigger ViT, the loader; tiny parity, then full parity in Colab.
3. **Lens:** embed all 5,000 photos once into `clip_vectors.pt`.
4. **Join:** the mapper and the prefix join (checked on a tiny GPT); then training in Colab.
5. **Judge:** `bleu4` by hand with parity; both baselines; scoring with `score.py`.
6. **Everyone:** caption the 500 test photos, save the three submission files, pick six
   examples (good and bad).

The Judge can start on day one: BLEU-4 and the most-common baseline need only the captions and
the split. The nearest-neighbour baseline needs the Lens's CLIP vectors (step 3), so write and
test its code on stand-in vectors until they are ready.

---

## Part 1 · Lens: OpenAI's weights in your own ViT

### Your ViT, grown to CLIP's size

CLIP's image encoder (Radford et al. 2021) is a Vision Transformer, the same design you built in
week 14: cut the image into patches, turn each patch into a vector, put a class token in front,
add position vectors, run transformer blocks, read the class token's row. ViT-B/32 is your week 14
model at full size, with four changes:

| | Week 14's ViT | CLIP ViT-B/32 |
|---|---|---|
| Image, patch | 32 × 32, patch 4 | 224 × 224, patch 32: 7 × 7 = 49 patches + 1 class token = 50 positions |
| Width, heads, blocks | small | 768 wide, 12 heads, 12 blocks |
| After the positions | straight into the blocks | a LayerNorm, `ln_pre`, first |
| The MLP's activation | P9's tanh GELU | QuickGELU (below) |
| The end | a classifier head | LayerNorm on the class token, then a bias-free `Linear(768, 512)` |

Build it from your own parts: week 14's `patchify` and P9's `TransformerBlock`, with the image
size, patch size and width read from the config (`CLIP_VIT_B32` in the template) and not fixed at
32 pixels. Two settings in each block: `qkv_bias=True`, because CLIP's attention has biases; and
week 14's `block.att.mask.zero_()`, because every patch may look at every other patch (P9's mask
was causal). Your package can load P9 and P13 code from the notebooks in `projects/` with
`atelier.nbimport.load_exports`, which runs a notebook's cells tagged `export`; week 14's
`patchify` and `ViT` cells are not tagged, so run those two cells by name the same way, or copy
them into your module and say so. ViT-B/32 holds 87,849,216 numbers in OpenAI's file.

### QuickGELU: the curve CLIP was trained with

**In plain words.** Each block's MLP bends its numbers with an activation curve. P9 used GELU's
tanh form. CLIP uses a cheaper curve, QuickGELU, that looks almost the same. Almost is not
enough: CLIP's weights were trained with QuickGELU, so they give the right answer only through
QuickGELU.

**By hand, at x = 1.** With σ the sigmoid, σ(z) = 1 / (1 + e^(−z)):

- QuickGELU: e^(−1.702) = 0.1823, so σ(1.702) = 1 / 1.1823 = 0.8458; times x = 1 gives **0.8458**.
- Tanh GELU: 0.5 · (1 + tanh(0.7979 · (1 + 0.044715))) = 0.5 · (1 + tanh(0.8336)) =
  0.5 · 1.6824 = **0.8412**.

A gap of 0.0046 at one point. Below, you will see what it does after twelve blocks.

![QuickGELU and tanh GELU from −4 to 3, nearly on top of each other; a close-up at x = 1 marks QuickGELU at 0.8458 and tanh GELU at 0.8412.](figures/quickgelu.png)

**The math.** GELU(x) = x · Φ(x), where Φ is the standard normal's cumulative distribution
function. Hendrycks & Gimpel (2016, §2) give two cheaper approximations:
0.5x(1 + tanh[√(2/π)(x + 0.044715x³)]), the one P9 used (√(2/π) = 0.7979), and

  QuickGELU(x) = x · σ(1.702x),

where σ(1.702x) stands in for Φ(x). The 1.702 is not derived from anything earlier in this
guide: it is the constant Hendrycks & Gimpel give so that σ(1.702x) stays close to Φ(x).

**The code.** A `QuickGELU` `nn.Module` in your Lens module, put in place of the GELU in each
block's `ff.layers`. PyTorch has no built-in QuickGELU (its `nn.GELU` has only the exact and the
tanh forms).

**Parity.** `test_kit.py` checks QuickGELU(1) = 0.8458 and checks it equals
`x * torch.sigmoid(1.702 * x)`, the line in OpenAI's `QuickGELU` in `clip/model.py`.

### The name map: OpenAI's weights, your names

**In plain words.** OpenAI's file stores each weight under OpenAI's name, in OpenAI's layout.
Your loader is a table: for each OpenAI name, which of your parameters it fills and how to
reshape it. This is week 11's GPT-2 loader again, with a different table. Three weights need more
than a copy: the attention's query, key and value come stacked in one tensor; the patch layer is
stored as a convolution; and the final projection is stored the other way round.

**By hand, at the tiny reference's size** (width 64, 4 heads, 2 blocks, patch 8, image 32,
output 32, the model in `tiny_clip_reference.pt`):

1. `in_proj_weight` is (192, 64). Rows 0–63 are the query's weight, rows 64–127 the key's, rows
   128–191 the value's: three (64, 64) pieces, in that order.
2. `conv1.weight` is (64, 3, 8, 8): 64 filters, each 3 colours × 8 rows × 8 columns. Reshaped to
   (64, 192), each row lists one filter's numbers in colour, row, column order: the same order
   week 14's `patchify` cuts a patch. `conv1` moves in steps of 8, the same as its size, so each
   filter lands on each patch exactly once, and its output there is the dot product of the
   filter's 192 numbers with the patch's 192 numbers: one output of a `Linear(192, 64)` whose
   weight row is that flattened filter. CLIP's `conv1` has no bias: set your patch layer's bias to 0.
3. Positions: image 32 with patch 8 gives 4 × 4 = 16 patches, plus the class token = 17. So
   `positional_embedding` is (17, 64).
4. `proj` is (64, 32), used as `x @ proj`. A `Linear(64, 32)` stores its weight as (out, in) =
   (32, 64) and computes `x @ W.T`, so it gets `proj.T`.

![The tiny reference's name map in the four steps of the list above: 1, in_proj_weight (192, 64) cut into query, key and value pieces of (64, 64); 2, one conv1 filter (3, 8, 8) laid out as 192 numbers in colour, row, column order; 3, 16 patches and a class token making 17 positions; 4, proj (64, 32) transposed to (32, 64).](figures/name_map.png)

**The math.** For block *i*, with C = 768 at full size:
W_query = in_proj_weight[0:C], W_key = in_proj_weight[C:2C], W_value = in_proj_weight[2C:3C]
(the same cut for `in_proj_bias`); embed.weight = conv1.weight.reshape(C, 3·P·P);
proj_layer.weight = proj.T. Every other weight is copied as it is. The full table:

| OpenAI name | Your parameter | Change |
|---|---|---|
| `conv1.weight` (768, 3, 32, 32) | patch layer `weight`, (768, 3,072) | `.reshape(768, -1)`; its bias set to 0 |
| `class_embedding` (768,) | class token (1, 1, 768) | reshape |
| `positional_embedding` (50, 768) | positions (1, 50, 768) | reshape |
| `ln_pre.weight` / `.bias` | the new LayerNorm's `scale` / `shift` | copy |
| `transformer.resblocks.i.ln_1`, `ln_2` `.weight` / `.bias` | `blocks[i].norm1`, `norm2` `scale` / `shift` | copy |
| `transformer.resblocks.i.attn.in_proj_weight` (2,304, 768), `in_proj_bias` | `att.W_query`, `W_key`, `W_value` `.weight` / `.bias` | cut in three (rows 0–767, 768–1535, 1536–2303) |
| `transformer.resblocks.i.attn.out_proj.weight` / `.bias` | `att.out_proj` | copy |
| `transformer.resblocks.i.mlp.c_fc`, `mlp.c_proj` `.weight` / `.bias` | `ff.layers[0]`, `ff.layers[2]` | copy |
| `ln_post.weight` / `.bias` | the final LayerNorm's `scale` / `shift` (on the class token) | copy |
| `proj` (768, 512) | `Linear(768, 512, bias=False).weight` | transpose: `proj.T` |

Why no transpose inside the blocks, when week 11 needed one: GPT-2 stores its layers as
`Conv1D`, (in, out); CLIP uses PyTorch's `nn.MultiheadAttention` and `nn.Linear`, which store
(out, in), the same as yours. `nn.Linear`'s weight is (out_features, in_features) (PyTorch docs,
https://docs.pytorch.org/docs/2.14/generated/torch.nn.Linear.html), and `nn.MultiheadAttention`
makes `in_proj_weight` as (3 · C, C) and `out_proj` as a Linear (its source,
`torch/nn/modules/activation.py`,
https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/activation.py). The tiny parity
test confirms the query, key, value order. The forward
order is: patches → class token in front → add positions → `ln_pre` → 12 blocks → `ln_post` on
the class token → the 512-number projection (OpenAI's `VisionTransformer.forward` in
`clip/model.py`, https://github.com/openai/CLIP/blob/main/clip/model.py).

**The code.** `build_clip_vit(cfg)` and `load_clip_visual(model, state_dict)` in your Lens
module. Check every name and shape before copying anything, and name the first one that does not
fit, so a wrong table fails loudly and leaves the model untouched. Accept the names with or
without the `visual.` prefix (OpenAI's whole-model file has it).

**Parity, two levels.** The measure is the **largest absolute gap** between your output and
OpenAI's, and the bar is 1e-4.

1. *Offline:* `test_kit.py`'s `test_tiny_parity` loads `tiny_clip_reference.pt` into your tiny
   build. It runs in a second and downloads nothing. A correct loader passes it; in the course's
   checks, tanh GELU in place of QuickGELU misses it by 1.94e-2, and patches cut in the wrong
   order miss it by 2.37.
2. *Full, in Colab:* get OpenAI's weights (below), load them into the full ViT-B/32, run the
   four kit images, and compare with `expected_vectors.pt`'s vectors. The course's build
   matched them to 4.05e-6.

**Getting the weights.** `data.download_openai_vitb32(cache)` downloads OpenAI's own
`ViT-B-32.pt` (354 MB) from the address in OpenAI's `clip/clip.py` and checks its SHA-256; then
`data.convert_openai_vitb32(path)` returns the image half as a plain dictionary in OpenAI's names,
ready for your loader. The course does not mirror this file, because OpenAI's MIT licence covers
its code and says nothing about redistributing the weights.

### Why the largest gap, and not cosine

Cosine similarity (PyTorch's `F.cosine_similarity`) compares only the direction of two vectors.
By hand: a = [1, 2] and b = [2, 4] have cosine (1·2 + 2·4) / (√5 · √20) = 10 / 10 = 1.0, a
perfect score, yet b is twice a, and their largest gap is |4 − 2| = 2. Cosine would call a build
whose outputs are twice too large perfect.

The real case, measured in the course's checks with the real weights: a build with tanh GELU in
place of QuickGELU has a cosine of about **0.95** to OpenAI's output on the kit images and
**0.97** on photos. That looks close. Its largest gap is **1.77** on the kit images (1.03 on
photos), roughly 10,000 to 18,000 times the 1e-4 bar. The correct build's gap is about **4e-6**. The
largest gap tells the two builds apart; cosine hardly does.

### Embed every photo once

Training never needs the pixels again once each photo has its vector. With your loaded ViT on
the GPU, `data.embed_all(model, cache)` downloads COCO's 5,000 val2017 photos (815 MB, checked
by SHA-256), prepares each one the way OpenAI's code does (`data.preprocess`: a bicubic resize,
a centre crop to 224 × 224, CLIP's mean and standard deviation per colour, as in `_transform` in
OpenAI's `clip/clip.py`, https://github.com/openai/CLIP/blob/main/clip/clip.py) and returns the ids
and a (5000, 512) tensor. Save it as `clip_vectors.pt` (about 10 MB) in your Drive cache. It
stays out of git: the template's `.gitignore` lists it. The course's run took 84 s for all 5,000
photos on a T4, and 300 s on a laptop CPU.

---

## Part 2 · Join: from one vector to a caption

### The prefix join

**In plain words.** GPT-2 reads a row of word vectors, each 768 numbers wide, and at every slot
predicts the next word. The mapper turns one image vector into K vectors of that same width, and
they go in front of the caption's word vectors. GPT-2 reads them as if they were K extra words
at the start. Training teaches the mapper to write a prefix that makes GPT-2 describe the photo.

**By hand** (the same caption and K = 2 as week 14's pipeline slide, with image vectors of 2
numbers and word vectors of 2 numbers, so W fits on one line). The mapper is one `Linear` from 2 to K · 2 = 4 numbers, with

  W = [[1, 0], [0, 1], [1, 1], [2, −1]] (4 × 2), b = 0, and the image vector v = [1, 2].

W·v = [1·1 + 0·2, 0·1 + 1·2, 1·1 + 1·2, 2·1 − 1·2] = [1, 2, 3, 0]. Viewed as (2, 2), that is two
prefix vectors: p1 = [1, 2] and p2 = [3, 0].

For the caption "a red circle" the rows GPT-2 reads, and what each slot must predict, are:

| Slot | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Input | p1 | p2 | a | red | circle |
| Target | −100 | a | red | circle | `<end>` |

Every slot predicts what comes after it. After p2 comes the first word, so the last prefix slot,
p2, predicts "a". After p1 comes p2, an image vector, which is not a word to predict, so p1's
target is −100: the label cross-entropy skips (week 13). After "circle" comes the end token.
Positions 0–4 come from GPT-2's own position table, prefix slots included. Shorter captions in a
batch are padded at the end, and padded slots get −100 too.

![The mapper by hand: v = [1, 2] through W (4 × 2) gives [1, 2, 3, 0], viewed as p1 = [1, 2] and p2 = [3, 0]; below, the inputs p1, p2, a, red, circle over the targets −100, a, red, circle, end. Full size: 512 → 7,680 → (10, 768).](figures/prefix_join.png)

**The math.** prefix = reshape(W·v + b, (K, C)), with W of shape (K·C, d_in). At full size
d_in = 512, K = 10, C = 768: W·v has 7,680 numbers, viewed as (10, 768), and the `Linear` holds
512 · 7,680 + 7,680 = 3,939,840 numbers. For a caption of T tokens, the inputs are (K + T, C) and
the targets are K − 1 values of −100, then the T tokens, then the end token (50256,
`<|endoftext|>`), then −100 for padding. ClipCap uses an MLP or a small transformer as its mapper
(§3.3); a single `Linear` is the simplest mapper that works, and an MLP is a stage 3 idea.

**The code.** `Mapper(d_in=512, k=10, d_model=768)`, which maps (B, 512) to (B, K, 768) with one
`Linear` and a `.view`; and `build_inputs_targets(prefix, token_ids, tok_emb, eot, max_tokens)`,
which returns inputs (B, K + T, C) and targets (B, K + T). Captions become tokens with
`tiktoken.get_encoding("gpt2")`, at most 30 a caption; the end token is a target only. Then your
`Captioner` runs GPT-2's own forward pass from the input vectors onward: add `pos_emb` for
positions 0..K + T − 1, then the blocks, the final norm and `out_head`.

**Parity.** `test_kit.py` checks the Mapper's shape and count and the targets of a K = 3 batch
with padding. Then check the join against GPT-2 itself: with LoRA's B matrices at zero (LoRA then
adds nothing), your captioner's logits at the caption slots must equal plain GPT-2's logits on
the same input vectors.

### The image vector's size, handled inside

CLIP's vectors (from photos prepared by `_transform` in OpenAI's `clip/clip.py`) differ in
length from photo to photo, and only their direction carries meaning: CLIP itself divides each
by its length before comparing it with a caption (`CLIP.forward` in `clip/model.py`).
Before the mapper, scale each vector to length 1 (L2 normalization), then multiply by √512
≈ 22.6.

**By hand, with 2 numbers in place of 512.** v = [3, 4] has length √(9 + 16) = 5, so v / 5 =
[0.6, 0.8], of length 1. Times √2 ≈ 1.414 (√d with d = 2) gives [0.85, 1.13]: both near size 1.

```
[3, 4]  --divide by its length 5-->  [0.6, 0.8]  --times √2 = 1.414-->  [0.85, 1.13]
length 5                              length 1                           each number near 1
```

The same at full size: after normalizing, the 512 squares add up to 1, so a typical square is
1/512 and a typical number is about 1/√512 ≈ 0.044; times √512 ≈ 22.6 brings each back to about
size 1, the size of input that `nn.Linear`'s starting weights are drawn for.

Do this **inside** your `Captioner` (in its forward pass, its loss and in `caption`), so every
caller passes raw CLIP vectors. The grader's tests pass raw vectors, and a caller who forgets to
normalize gets nonsense.

### What trains, and how much

GPT-2's own 124 million numbers stay frozen. What trains is the mapper and the LoRA pairs from
week 13: `freeze_and_add_lora(gpt, 16, 16)`, with LoRA on `out_head` too. A rank-r LoRA pair on a
layer from d_in to d_out adds r · (d_in + d_out) numbers (Hu et al. 2021). Each block has four
768 → 768 layers (`W_query`, `W_key`, `W_value` and `out_proj`; 16 × 1,536 each) and two MLP
layers (`ff.layers[0]`, 768 → 3,072, and `ff.layers[2]`, 3,072 → 768; 16 × 3,840 each):
12 blocks × 16 × (4 · 1,536 + 2 · 3,840) = 2,654,208. `out_head` (768 → 50,257) adds
16 × 51,025 = 816,400. With the mapper's 3,939,840, that is **7,410,448** trained numbers.

### Training on Colab, and surviving a disconnect

The course's recipe (the config `week15`, `manufacture`): AdamW with learning rate 8e-4 for the
LoRA pairs and 1e-3 for the mapper, weight decay 0.01, 5% warmup then a cosine decay, gradient
clipping at 1.0, batches of 32 (photo, caption) pairs from the 20,000 training pairs
(`data.training_pairs`: 4,000 photos × 5 captions), 1,250 steps (two passes over the pairs),
seed 1851.

Colab's free runtimes stop when you are idle, after a time Google does not publish, and run for
12 hours at most (Colab FAQ). So assume the session can end at any moment: every 250 steps, save
the LoRA pairs, the mapper, AdamW's state, the step, the sampler's place and the random state to
your Drive cache, and make a rerun start from the newest file. A run that resumes must take the
same steps as one that never stopped: test that on a tiny GPT on your laptop. Kaggle works the
same way with its cache in `/kaggle/working`.

`first_batch_ids(cfg, split, captions)` returns the photo ids of the first batch your training
loader draws. The grader calls it to check that training only ever sees training photos.

**Training on a CPU?** Call `torch.set_flush_denormal(True)` before training. Without it,
AdamW's running averages for rarely seen tokens shrink into "denormal" floats (smaller than
about 1.2e-38), which x86 CPUs process many times slower: the course's laptop run slowed from
3 s a step to 54 s a step. The flag acts only on the CPU. The PyTorch docs list the chips it works on: x86 chips with SSE3,
which every recent Intel or AMD laptop has, and AArch64 (64-bit ARM) chips such as Apple's
M-series. On the laptop CPU, with the flag,
a step took 4.4 s on average (300-step run). On a T4 the course's 1,250 steps took 392 s in
all (about 0.3 s a step), with 2.6 GB of GPU memory at the peak.

### Captions, and the file you submit

`caption(model, vectors, max_tokens=30)` writes one caption per raw CLIP vector, greedily: at
each step, take the highest-scoring token, stop at the end token. Return the decoded tokens as
they are (spaces at the ends may be stripped): no capitals added, no full stop removed, no
spaces collapsed. The grader checks that each caption is exactly the tokens your model picked,
so tidy text for display somewhere else. `save_captioner` writes only
the LoRA pairs and the mapper (GPT-2's frozen weights can be fetched again), about 30 MB in
float32, and `load_captioner(path)` rebuilds the model from it. GitHub blocks files larger than
100 MiB (GitHub Docs), so `checkpoints/captioner.pt` goes in git as an ordinary file.

---

## Part 3 · Judge: how good are the captions?

### BLEU-4, by hand

**In plain words.** BLEU (Papineni et al. 2002) counts how many of the caption's word runs
(**n-grams**: single words, pairs, triples, runs of four) appear in the reference captions
people wrote for the same photo. Two guards stop cheating. **Clipping:** an n-gram counts at
most as many times as it appears in the one reference that holds it most often, so "the the the"
against "the cat" matches 1/3, not 3/3. **The brevity penalty:** a caption shorter than the
references loses points, so writing three sure words is not a winning move.

**By hand.** The caption "a cat sits on the mat", against the references "a cat sits on a mat"
and "the cat is on the mat":

- n = 1: all 6 words appear: 6/6. n = 2: "a cat", "cat sits", "sits on", "on the", "the mat":
  5/5.
- n = 3: "a cat sits", "cat sits on", "on the mat" appear; "sits on the" does not: 3/4.
- n = 4: only "a cat sits on" appears: 1/3.
- The caption has c = 6 words and the closest reference length is r = 6, so the brevity penalty
  is 1.
- BLEU-4 = (1 · 1 · 3/4 · 1/3)^¼ = 0.25^¼ = 0.7071, reported ×100 as **70.71**.

![The caption's n-grams in four rows, filled where a reference holds them: 6/6, 5/5, 3/4 ("sits on the" unmatched), 1/3; BLEU-4 = 0.25^¼ = 0.7071.](figures/bleu_ngrams.png)

**Why corpus-level.** The caption "a cat on the mat" alone matches 5/5, 3/4, 1/3 and 0/2: no
4-gram matches, so its own BLEU-4 is 0. Scored over a whole test set, BLEU adds the matched and
total counts over every caption first, then divides once per n. The two captions together (two
photos, each with the same two references): p1 = (6 + 5)/(6 + 5) = 11/11, p2 = (5 + 3)/(5 + 4) =
8/9, p3 = (3 + 1)/(4 + 3) = 4/7, p4 = (1 + 0)/(3 + 2) = 1/5 (not 0); c = 6 + 5 = 11; r adds each
caption's closest reference length, 6 + 6 = 12; BP = e^(1 − 12/11) = 0.9131; BLEU-4 = 0.9131 ·
(1 · 8/9 · 4/7 · 1/5)^¼ = 0.9131 · 0.5646 = 0.5155, reported as **51.55**.

**The math.**

  BLEU-4 = BP · (p1 · p2 · p3 · p4)^(1/4),  pn = clipped n-gram matches / caption n-grams,

summed over the corpus before dividing, with BP = 1 if c ≥ r, else e^(1 − r/c). When two
references are equally close in length, take the shorter.

**The code.** `bleu4(hypotheses, references)` in your Judge module, corpus-level, 0–100, written
by hand: it may not import `nltk` or `score.py`. Split words the way `score.py`'s `tokenize`
does: lower case, words matching `[a-z0-9']+`.

**Parity.** `test_kit.py` checks 70.71, 51.55 and the 0. Then compare with
`100 * corpus_bleu(...)` from `nltk` (its `corpus_bleu`, default weights ¼ each) on your test
captions. They agree whenever every caption has at least four words; `nltk` counts a shorter
caption a little differently. `nltk`'s call is Lucien's way, and `score.official_bleu4` uses it.

### CIDEr-D, by hand (given in `score.py`)

**In plain words.** CIDEr (Vedantam, Zitnick & Parikh 2015) asks whether the caption says what
people said about **this** photo, and rewards the rare words most. An n-gram that every photo's
references contain ("on the") says nothing about this photo and weighs 0; one that only this
photo's references contain ("the mat") weighs the most. Each caption becomes a vector of weighted
counts and is compared with each reference's vector by cosine. CIDEr-D, the paper's version
built "to help defend against the future gaming" of the score (§8), adds a length penalty, caps
the caption's counts at the reference's (BLEU's clipping), and does no word stemming (cutting
words down to a root, so that "sitting" and "sits" would count as the same word).

**By hand** (bigrams only, a 3-photo test set, one reference each): photo A "the cat is on the
mat", photo B "the cat sat on the sofa", photo C "a dog is on the grass". The caption for A is
"cat is on the mat" (c = 5 words; its reference has r = 6).

- Rarity weight = log(3 / photos whose references hold the bigram), natural log: "the mat" and
  "cat is" appear for 1 photo, log(3/1) = 1.0986; "the cat" (A, B) and "is on" (A, C),
  log(3/2) = 0.4055; "on the" is in all three, log(3/3) = 0.
- Vectors (count × weight) over [the cat, cat is, is on, on the, the mat]: caption
  [0, 1.0986, 0.4055, 0, 1.0986], reference [0.4055, 1.0986, 0.4055, 0, 1.0986]. The caption's
  counts are capped at the reference's (no cap bites here).
- Dot product 1.0986² + 0.4055² + 1.0986² = 1.2069 + 0.1644 + 1.2069 = 2.5783; lengths
  √2.5783 = 1.6057 and √(2.5783 + 0.1644) = 1.6561; cosine 2.5783 / (1.6057 · 1.6561) = 0.9696.
- Length penalty e^(−(c − r)² / (2 · 6²)) = e^(−1/72) = 0.9862. The 6 (σ) is a constant the
  CIDEr-D authors fixed.
- Bigram score = cosine × length penalty × 10 (the 10 is part of CIDEr-D's definition; see
  "The scale" below) = 0.9696 × 0.9862 × 10 = **9.56**.

![The two weighted bigram vectors side by side over the cat, cat is, is on, on the, the mat: the caption has 0 where the reference has 0.4055 for "the cat"; "on the" is 0 in both.](figures/cider_vectors.png)

**The math.** For each n = 1..4, CIDEr-D_n = (10 / m) · Σ over the m references of
(capped caption · reference) / (‖caption‖ · ‖reference‖) · e^(−(c − r)²/(2σ²)), σ = 6. Only the
dot product uses the capped caption vector; the length ‖caption‖ is the uncapped one's. CIDEr-D is the mean
over n = 1..4, averaged over the photos (Vedantam et al. 2015, §8, eq. 4–5).

**The scale.** The ×10 is part of the definition, so a single perfect bigram match scores 10. A
whole test set's CIDEr-D is far lower: ClipCap's best is about 1.13 under this definition, the
number the COCO toolkit prints. Papers then multiply by 100, as with BLEU, and report it as 113.08
(ClipCap, Table 1). `score.cider_d` reports the ×100 number, so your table sits on the papers'
scale; `score.cider_d_ngram` gives the definition's ×10 number, and
`cider_d_ngram("cat is on the mat", [photo A], [[A], [B], [C]], n=2)` is 9.56.

**The code and parity.** You do not type CIDEr-D: it is `score.cider_d`, given. Run
`cider_d_ngram` on the example above and check you get 9.56; that is your parity check on these
numbers. The course checked `score.cider_d` against the COCO toolkit's own CIDEr-D code
(pycocoevalcap's `Cider`, https://github.com/salaniz/pycocoevalcap): on 50 made-up photos, given
the same tokens, the two agree to 1e-7 once the toolkit's number is multiplied by 100.

### Tokens for scoring

Both scores use `score.tokenize`: lower case, words `[a-z0-9']+`. This is not the COCO toolkit's
tokenizer, so your numbers sit near published ones, not on them.

### Two baselines to beat

- **Most common caption:** write the training set's most common caption for every photo. A floor.
- **Nearest neighbour:** for each test photo, find the training photo whose CLIP vector has the
  highest cosine with its own, and copy that photo's first caption. Karpathy & Fei-Fei (2015,
  §4.2) used this baseline (with L2 distance on another network's features). It is strong,
  because CLIP's vectors already know what is in a photo.

The grader rescores both baselines with its own code, so build them by these rules to match it:

- *Most common:* count the 20,000 training captions after making each lower case and removing
  any full stops and spaces at its end, so "A cat." and "a cat" count as one caption. Write that
  lower-case form for every test photo. A tie goes to the caption seen first, going through the
  training ids in the split file's order and each photo's captions in `data.load_captions`'s
  order.
- *Nearest neighbour:* scale every vector to length 1, then the cosine is a dot product. A tie
  goes to the training photo that comes first in the split file. Copy that photo's first caption
  in `data.load_captions`'s order, as it is. The grader uses its own copy of the CLIP vectors,
  so a few near-ties can flip if yours were made on a GPU.

**The target:** your captioner's CIDEr-D on the 500 test photos beats nearest neighbour's.

**Measured** (the course's runs, on the 500 test photos):

| On the 500 test photos | BLEU-4 | CIDEr-D |
|---|---|---|
| Most common caption ("a large long train on a steel track") | 0.0 | 2.3 |
| Nearest neighbour | 12.8 | 54.0 |
| The course's captioner, 300 steps (laptop CPU) | 22.7 | 84.4 |
| The course's captioner, 1,250 steps (Colab T4) | 26.8 | 98.1 |

ClipCap reports a CIDEr-D of 113.08 (transformer mapper, GPT-2 frozen) and 108.35 (MLP mapper,
GPT-2 fine-tuned) on another split, the Karpathy split, with about 120,000 training photos
(ClipCap §4); you train on 4,000.

Look at the failures, not only the scores. In the course's 300-step run, a photo of "a little boy
sitting on a skateboard and riding it" got "A boy is standing in the middle of a park.": the boy
is right, the skateboard is missing. The 1,250-step run wrote "A young boy is standing in a yard
with a skateboard.": the skateboard is found, but he is sitting on it, not standing. Your six examples should show both kinds.

---

## Submitting

Three files, committed to your team repo, names fixed:

- `checkpoints/captioner.pt`: from your `save_captioner`.
- `results/test_captions.json`: `{image_id: caption}` for the 500 test photos.
- `results/scores.json`: `{"bleu4": .., "cider_d": .., "baseline_common": {"bleu4": ..,
  "cider_d": ..}, "baseline_nn": {"bleu4": .., "cider_d": ..}}`, every number from
  `score.official_bleu4` and `score.cider_d` (not your own `bleu4`). The grader rescores your
  captions with the same `score.py`; your numbers must match the grader's.

`clip_vectors.pt` stays out of git. The grader re-embeds 50 test photos with your ViT and
re-captions the test photos with your saved model, so the files must come from the code in your
repo.

## Sources

- Mokady, Hertz & Bermano. ClipCap: CLIP Prefix for Image Captioning. arXiv, 2021.
  https://arxiv.org/abs/2111.09734 (§3.1 the prefix, §3.3 the mapping network, Table 1 the scores)
- Radford et al. Learning Transferable Visual Models From Natural Language Supervision. arXiv,
  2021. https://arxiv.org/abs/2103.00020
- OpenAI. CLIP (code, model card and licence). https://github.com/openai/CLIP
  (`clip/model.py`: `QuickGELU`, `VisionTransformer`; `clip/clip.py`: preprocessing, weight URLs)
- Hendrycks & Gimpel. Gaussian Error Linear Units (GELUs). arXiv, 2016.
  https://arxiv.org/abs/1606.08415 (§2, the two approximations)
- Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. arXiv, 2021.
  https://arxiv.org/abs/2106.09685
- Papineni, Roukos, Ward & Zhu. Bleu: a Method for Automatic Evaluation of Machine Translation.
  ACL 2002. https://aclanthology.org/P02-1040/
- Vedantam, Zitnick & Parikh. CIDEr: Consensus-based Image Description Evaluation. CVPR 2015.
  https://openaccess.thecvf.com/content_cvpr_2015/html/Vedantam_CIDEr_Consensus-Based_Image_2015_CVPR_paper.html
  · https://arxiv.org/abs/1411.5726 (§8, CIDEr-D)
- Karpathy & Fei-Fei. Deep Visual-Semantic Alignments for Generating Image Descriptions.
  CVPR 2015.
  https://openaccess.thecvf.com/content_cvpr_2015/html/Karpathy_Deep_Visual-Semantic_Alignments_2015_CVPR_paper.html
  (§4.2, the nearest-neighbour baseline)
- Lin et al. Microsoft COCO: Common Objects in Context. ECCV 2014. https://arxiv.org/abs/1405.0312
  · terms of use: https://cocodataset.org/#termsofuse
- Chen et al. Microsoft COCO Captions: Data Collection and Evaluation Server. arXiv, 2015.
  https://arxiv.org/abs/1504.00325
- NLTK docs: `nltk.translate.bleu_score.corpus_bleu`.
  https://www.nltk.org/api/nltk.translate.bleu_score.html
- PyTorch docs (2.14): `torch.nn.GELU`, `torch.nn.Linear`, `torch.nn.MultiheadAttention`,
  `torch.nn.functional.cross_entropy` (`ignore_index`, default −100),
  `torch.nn.functional.cosine_similarity`, `torch.set_flush_denormal`.
  https://docs.pytorch.org/docs/2.14/
- Google Colab FAQ (idle timeouts, 12 hours at most). https://research.google.com/colaboratory/faq.html
- GitHub Docs. About large files on GitHub (files over 100 MiB are blocked).
  https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github
