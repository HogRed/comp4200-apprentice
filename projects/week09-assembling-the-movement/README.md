# Week 9 · The Assembled Movement

*A letter, delivered to the atelier*

> Apprentice,
>
> For eight weeks you have made parts: a balance, a train of gears, a mainspring of noise, and
> lately the clerks who read a strip while sealing each sign from those that follow it. A
> drawer of parts is not a watch.
>
> Bring me the movement. Every part steadied, every part in its place, twelve stages from the
> first wheel to the hand, and nothing yet wound. I do not expect it to keep time. I expect it
> to tick.
>
> When it ticks, set it beside the Federal workshop's own and show me, part for part, that
> yours is built the same.
>
> — Maître Girardet, La Chaux-de-Fonds

**Objectives**
- Paste your week 8 attention into Part A (see "Part A" below), so that every block you build
  runs on your own clerks.
- Build **layer normalization** (LayerNorm) by hand: for each token, subtract the mean of its
  numbers and divide by their standard deviation, so the token has mean 0 and variance 1, then
  stretch and shift the result with two learned vectors, `scale` and `shift`. For `[1, 1, 3, 3]`
  the mean is 2 and the variance is 1, so the output is `[-1, -1, 1, 1]`. Check it against
  `nn.LayerNorm`.
- Build **GELU** (Gaussian Error Linear Unit), a smooth cousin of ReLU: large positive numbers
  pass through almost unchanged, large negative numbers become almost 0, and near 0 the curve
  bends instead of snapping. You write the tanh form that GPT-2 uses:
  GELU(x) ≈ 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³))). At x = 1: √(2/π)·1.044715 = 0.8336,
  tanh = 0.6824, so 0.5·1.6824 = 0.8412. Then build the **feed-forward block**, which works on
  each token alone: it widens each token from C numbers to 4C (768 to 3,072 in GPT-2 small),
  applies GELU, and narrows it back to C. Check both against PyTorch's.
- Wire attention and the feed-forward block into one **pre-LN transformer block** with
  **shortcuts**. A shortcut adds a part's input back to the part's output, `x + f(x)`, so the
  input skips past the part. **Pre-LN** puts LayerNorm before each part, inside the shortcut's
  branch: `x + f(LayerNorm(x))`. (The original Transformer put it after the add, which is
  called post-LN.) Check your block against `nn.TransformerEncoderLayer` (PyTorch's
  `nn.TransformerEncoderLayer` matches it with `norm_first=True`).
- Stack twelve blocks between a token-and-position embedding and an output layer to make
  `GPTModel`, with the sizes of GPT-2 small. The output layer gives **logits**: one raw score
  for each of the 50,257 tokens in the vocabulary, before softmax turns the scores into
  probabilities. Count its parameters: 163,009,536. GPT-2 small is called a 124M model because
  it uses **weight tying**, which reuses the token-embedding matrix as the output layer's
  weight, so that one matrix is stored once instead of twice. Your model leaves them separate
  (week 11 ties them); you will work out the 124,412,160 that tying would leave.
- Write `generate_text_simple`, **greedy decoding**: take the logits for the last position, pick
  the token with the highest score, append it, and repeat.
- Run Part F, an experiment: the same twelve untrained blocks wired four ways (with and without
  LayerNorm, with and without shortcuts). You write `activation_spread`, which returns the
  standard deviation of the numbers going into the first block and coming out of each block (13
  numbers for 12 blocks). Then read what happens to the spread and to the gradient reaching the
  input.
- Answer the three written questions in the notebook (after Part F).

**Words you will meet:** `B` (batch), `T` (positions), `C` (width, `emb_dim`), `4C` (the
feed-forward block's inner width), `V` (the vocabulary, `vocab_size`), `H` (heads, `n_heads`)
and `D_h` (one head's width, `C / H`).

**Before you start:** watch this week's three videos. Tuesday's exercise works LayerNorm, GELU and
the feed-forward block by hand and then in code; Thursday's builds one block. The notebook's
small examples are the ones from the lectures, so you can check each step by hand first.

**What's in the notebook:** Parts A-F: your attention from week 8, LayerNorm, GELU and the
feed-forward block, the transformer block, the whole model with generation, and the Part F
experiment. Lucien's library versions (`nn.LayerNorm`, `nn.GELU`, `nn.TransformerEncoderLayer`
and `nn.TransformerEncoder`) and the written answers come after Part F. Nothing trains this
week: the model starts with random weights. Week 10 trains it, and week 11 loads GPT-2's weights
into it by the same names, so keep the names the notebook gives you.

**Part A: paste your week 8 attention.** Copy the bodies of your week 8 `causal_mask`,
`masked_softmax` and `dropout`, and the body of `MultiHeadAttention.forward`, into Part A's
cells. `MultiHeadAttention.__init__` is given.
- Part A carries no points in P9. The grader builds your blocks and your model around a correct
  reference attention, so a bug in your week 8 attention does not cost you points a second time.
- Fix week 8 first anyway. Your own runs, the notebook's printed numbers and the public tests on
  your pull request all use the attention you paste, so a week 8 bug will make them fail.
- One public test, `test_p8_attention_ready`, runs your pasted attention on week 8's
  three-token example, so a broken paste shows at once. It is not scored.

**Keep `nn.LayerNorm`, `F.layer_norm`, `nn.GELU`, `F.gelu`, `nn.TransformerEncoderLayer`,
`nn.TransformerEncoder`, `nn.MultiheadAttention` and `F.scaled_dot_product_attention` out of the
cells tagged `export`.** The tests make those functions raise an error while your exported cells
run, and they also read your exported code. Two things to know:
- `nn.Dropout` and `torch.softmax` are fine this week: you wrote both by hand in week 8, and the
  generation loop may call `torch.softmax`. Exported cells import only `torch`, `torch.nn` and
  `math`.
- Every tensor you create inside an exported function passes `device=` (for example
  `torch.arange(T, device=in_idx.device)`), so your code runs on a GPU as well as on a CPU. The
  exception is a parameter that `__init__` creates, such as `LayerNorm`'s given `scale` and
  `shift`; those follow the module when it is moved.

**About the generated words.** The model writes real GPT-2 tokens, but in an order that means
nothing. The tokens come from GPT-2's 50,257-token vocabulary, built by OpenAI for GPT-2 (which
was trained on web text); most are whole words or common word pieces. Greedy decoding always
picks the highest-scoring token, and the scores come from random, untrained weights. The seed is
fixed, so you see the same words every run. If you create the layers in a different order, the
random weights change, and so do the words.

**Data:** none. The prompt, "The master looked at", comes from `atelier/config.py`. The notebook
turns it into tokens with GPT-2's tokenizer through `tiktoken` (GPT-2's files are from OpenAI's
GPT-2 release, Modified MIT License, <https://github.com/openai/gpt-2>); `tiktoken` downloads
GPT-2's files the first time you use them and caches them.

**Estimated time:**
- Work: 6-8 hours.
- `bench` (graded): about 20 seconds for the whole notebook on a laptop CPU. It builds the full
  124M-size model, writes 10 new tokens, and runs Part F's twelve blocks. Nothing trains, so no
  GPU is needed.
- `manufacture` (optional): about the same, 20 seconds on a laptop CPU, with 30 new tokens
  instead of 10.

**On Colab:** after the `--no-deps` install of the atelier wheel, run
`!pip install -q tiktoken regex` in a cell of its own, because the wheel route does not install
this week's two extra libraries.

**Check your work:** `uv run pytest projects/week09-assembling-the-movement`

**Submit:** this project is released on Thursday of week 9. Push your `week09` branch, open a
pull request into your own `main`, and paste the pull request link into Canvas by Wednesday of
week 10 at 11:59 pm. Work up to 48 hours late loses 20 points out of 100; after that it is not
accepted.

**Grading (100 points)**

| Part | Points |
|---|---|
| Public tests (the checks on your pull request) | 30 |
| Additional grading tests | 30 |
| Code reading: shape comments, docstrings, type hints, the reasons for the choices in your code | 25 |
| Written answers | 15 |
