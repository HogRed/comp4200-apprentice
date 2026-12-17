# Week 8 · The Sealed Strip

*A letter, delivered to the atelier*

> Apprentice,
>
> Your machine read the strips well, too well. My clerks found it had been reading each sign's
> answer off the strip itself: the very next sign, which a clerk decoding a live dispatch has not
> yet received. Seal every sign from those that come after it, and let us see what it can honestly
> do.
>
> And one clerk reading a strip asks one question at a time. Give me several clerks, each reading
> the whole strip at once for a different thing, and one desk where their notes are joined.
>
> Show me your clerks agree with the Federal workshop's own machine, sign for sign.
>
> — A. Brandt, Federal Post Office, Bern

**Objectives**
- Build a **causal mask**: a grid of True and False, one row per token, where True marks a later
  token that this token must not see. For three tokens, row 0 hides tokens 1 and 2, row 1 hides
  token 2, and row 2 hides nothing. Write `masked_softmax`, which fills the hidden scores with
  minus infinity before it turns each row into weights, so a hidden token gets a weight of exactly
  0 and the visible weights still add up to 1. Then write `causal_attention`: week 7's scaled
  dot-product attention with the mask added. Check it against
  `F.scaled_dot_product_attention(..., is_causal=True)`.
- Write **dropout**: during training, set each attention weight to 0 with chance `p`, and divide
  the weights that survive by `1 - p`, so that on average the layer sees the same total. With
  p = 0.5, a weight of 0.4 becomes 0 or 0.8, each half the time, so its average stays 0.4. When the
  model is evaluated (`eval()`), dropout does nothing. You write it by hand, including a check that
  raises `ValueError` unless 0 <= p < 1, even when the model is not training.
- Build `CausalAttention`, one **head** (one set of query, key and value layers, reading the whole
  strip for one kind of pattern) with the mask and dropout in place. It raises a clear
  `ValueError` unless the input has shape (B, T, C), with C equal to the layer's input width and T
  no longer than `context_length`.
- Build many heads two ways. `MultiHeadAttentionWrapper` runs several `CausalAttention` heads
  side by side and joins their outputs. `MultiHeadAttention` does the same work with one set of
  larger layers, cut into heads by reshaping. Each head sees a slice of the width called the
  **head width**: the total width `D` divided by the number of heads `H`, written `D_h`. After the
  heads are joined, an **output projection** (`out_proj`, one more `nn.Linear`) mixes their notes
  into a single vector per token. `D` must divide evenly by `H`, or `MultiHeadAttention` raises `ValueError`. `copy_heads_into` copies the wrapper's weights into the
  split-heads module, so you can show the two give the same answer. `load_into_torch` copies your
  weights into `nn.MultiheadAttention`, so you can show your clerks agree with PyTorch's own.
- Rerun week 7's experiment honestly: train the next-token model with the mask, once with one head
  and once with several, and compare the losses with week 7's and with the bigram baseline the notebook computes (about
  6.8): a model that predicts each token only from the one before it, by counting pairs in the
  training text.
- Answer the three written questions in the notebook (after Part E).

**Words you will meet:** the shape letters `B` (batch), `T` (positions), `C` (input width), `D`
(total query, key and value width), `H` (number of heads) and `D_h` (the head width, `D / H`; in
code, `head_dim`). The code calls the window length `context_length`. In code, C is `d_in`, D is
`d_out`, H is `num_heads` and D_h is `head_dim`. From this week the scores are multiplied by
$1/\sqrt{D_h}$ before the softmax, using the width each head scores with. With one head, D_h = D,
so this is week 7's $1/\sqrt{D}$.

**Before you start:** watch this week's three videos. Tuesday's exercise works the mask, dropout
and two heads by hand and then in code; the notebook's small examples are the ones from the
lectures, so you can check each step by hand first. There is no Thursday exercise: Thursday is the
midterm.

**What's in the notebook:** Parts A-E: the causal mask and `causal_attention`, dropout, one causal
head, many heads, and the honest rerun on last week's story (see Data). Lucien's library version
(`nn.MultiheadAttention` and `F.scaled_dot_product_attention`) and the written answers come after
Part E. **Every module raises an error until Part A is done**, because the given `__init__` of each module
calls your `causal_mask`; start at the top.

**Keep `nn.MultiheadAttention`, `F.scaled_dot_product_attention`, `F.dropout`, `nn.Dropout` and
every library softmax out of the cells tagged `export`.** The tests make those functions raise an
error while your exported cells run, and they also read your exported code. Two things to know:
- The tests reject any exported cell that uses or imports a library function whose name contains
  `softmax` (for example `torch.softmax`), or is named `dropout`, `native_dropout` or `Dropout`
  (for example `F.dropout`), `scaled_dot_product_attention` or `multi_head_attention_forward`.
  Your own `masked_softmax` and `dropout` are fine.
- `nn.MultiheadAttention` is allowed only inside `load_into_torch`, which builds one for you. In
  non-export cells, write `F.scaled_dot_product_attention` with its `F.` in front.
- Every tensor you create inside an exported function passes `device=` (for example
  `torch.ones(3, 3, device=device)`), so your code runs on a GPU as well as on a CPU.

**Mask conventions:** your `causal_mask` and `nn.MultiheadAttention`'s boolean `attn_mask` read
True as blocked. `F.scaled_dot_product_attention`'s boolean mask reads True as allowed, so use
`is_causal=True` there.

**Data:** Jules Verne, "Master Zacharius" (1854), in the English translation printed in *A Winter
Amid the Ice, and Other Thrilling Stories*, Project Gutenberg eBook #28657, public domain in the
USA, <https://www.gutenberg.org/ebooks/28657>. It is the same story as last week. It is cut into
tokens with GPT-2's tokenizer through `tiktoken` (GPT-2's files are from OpenAI's GPT-2 release,
Modified MIT License, <https://github.com/openai/gpt-2>). The story ships inside `atelier`, so it
needs no download; `tiktoken` downloads GPT-2's files the first time you use them and caches them.

**Estimated time:**
- Work: 6-8 hours.
- `bench` (graded): about half a minute for the whole notebook on a laptop CPU on AC power. It trains two one-layer models of width 64 for 300 steps on windows of 32
  tokens: one with 1 head and one with 4 heads, both with dropout 0.1. Expect validation losses of
  about 6.0 for each (5.994 with 1 head, 6.049 with 4), against the bigram baseline of 6.814.
- `manufacture` (optional this week): about a minute on a laptop CPU, longer when the machine is busy. It
  uses windows of 256 tokens, batches of 4 and width 64, and trains two models for 300 steps, one
  with 1 head and one with 4 heads. Run on a laptop
  CPU, it reached validation losses of about 6.05 (1 head) and 6.10 (4 heads).

**On Colab:** after the `--no-deps` install of the atelier wheel, run
`!pip install -q tiktoken regex` in a cell of its own, because the wheel route does not install
this week's two extra libraries.

**Check your work:** `uv run pytest projects/week08-attention-part-two`

**Submit:** this project is released after Thursday's exam. Push your `week08` branch, open a pull
request into your own `main`, and paste the pull request link into Canvas by Wednesday of week 9
at 11:59 pm.

**Grading (100 points)**

| Part | Points |
|---|---|
| Public tests (the checks on your pull request) | 30 |
| Additional grading tests | 30 |
| Code reading: shape comments, docstrings, type hints, the reasons for the choices in your code | 25 |
| Written answers | 15 |
