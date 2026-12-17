# Week 7 · The Cross-Reference

*A letter, delivered to the atelier*

> Apprentice,
>
> Your code book works, and my clerks thank you. They now meet a new trouble. A sign alone does not
> say what it means: "bank" in a dispatch from Geneva is a house of money, and in one from the Aar
> it is the river's edge. A good clerk reads each sign by glancing at the others in the strip,
> some more than others, and blends what he finds.
>
> I want a machine that does this for every sign at once. For each sign it must ask a question of
> every other, weigh the answers, and carry away a blend. It must learn which questions to ask, and
> it must refuse a strip of the wrong shape rather than read it wrongly.
>
> When you have built it, set it to guess each next sign of a long dispatch. Tell me honestly what
> it learned.
>
> — A. Brandt, Federal Post Office, Bern

**Objectives**
- Write a **softmax** that turns any row of scores into weights, and that stays correct for scores
  of 1000 and for scores of minus infinity. A score of minus infinity means "give this token no
  weight at all": next week's mask uses it to hide future tokens, so your softmax must turn it into
  a weight of exactly 0, never into `nan`. It works on the last axis of a tensor of any shape.
- Build **self-attention without weights** on three tokens. An **attention score** says how well
  one token matches another: here, a dot product of two vectors. An **attention weight** is a score
  after softmax, so the weights in a row are not negative and add up to 1. A **context vector** is
  a token's new vector: the average of all the tokens' vectors, each counted in proportion to its
  weight.
- Write **scaled dot-product attention** for any batch shape: queries of shape `(..., T, D)`, keys
  `(..., T_k, D)` and values `(..., T_k, D_v)`, where `...` is any number of leading axes, such as `(B,)`
  or none at all (the letters are listed under "Words you will meet" below). Each token gets three learned views of
  itself: a **query** (what it asks with), a **key** (what it is matched by) and a **value** (what
  it hands over when chosen). Queries are scored against keys, and each score is divided by $\sqrt{D}$
  (that is, multiplied by the **scale** $1/\sqrt{D}$, where $D$ is the width of the keys), turned
  into weights by your softmax, and used to blend the values. The function refuses inputs of the wrong shape with a clear `ValueError`.
  Check it against PyTorch's `F.scaled_dot_product_attention`.
- Package it as a `SelfAttention` module with trainable query, key and value layers (`nn.Linear`),
  and move weights between `nn.Linear`'s layout and the layout you write on paper. On paper
  $W_q$ has shape `(C, D)` and you compute `X @ W_q`; `nn.Linear(C, D)` stores its `.weight` with
  shape `(D, C)` and computes `X @ weight.T`, so $W_q$ = `layer.weight.T`.
- Train one attention layer to guess the next token of Verne's story, read its attention weights,
  and explain what it learned. The result looks too good, and you will find out why: a loss far
  below the simple next-token count baseline the notebook computes (about 6.8) is the clue the
  first written question asks you to explain.
- Answer the three written questions at the end of the notebook (after Part E).

**Words you will meet:** the shape letters `B` (batch), `T` (query positions), `T_k` (key positions;
the same as `T` in self-attention), `C` (input width), `D` (query and key width), `D_v` (the value
width), and `n_vocab` (the vocabulary size, the number of different tokens; the code calls it
`vocab_size`). Two capital letters name matrices, not sizes: `S` is the score matrix you compute
in Part B (`S = X Xᵀ`), and `V` is the value matrix in Part C. That is why the vocabulary size is
written `n_vocab` and not `V`.

**Before you start:** watch this week's three lecture decks (three videos in all). Tuesday's exercise computes scores, weights
and context vectors on paper and then in code, and Thursday's builds queries, keys and values. The
notebook's attention examples are the ones from the lectures, so you can check each step by hand first.

**What's in the notebook:** Parts A-E: softmax, attention without weights, scaled dot-product
attention, the module, and a training run on Verne's story. Lucien's library version (the same
computation with `F.scaled_dot_product_attention` and `nn.MultiheadAttention`) and the written
answers come after Part E.

**Keep `F.scaled_dot_product_attention`, `nn.MultiheadAttention` and every library softmax out of
the cells tagged `export`.** The tests make those functions raise an error while your exported cells run,
and they also read your exported code. Two rules follow, so they do not catch you by surprise:
- Any name in an exported cell that contains the word `softmax`, whether it is an attribute
  (`torch.softmax`, `F.softmax`, `x.softmax`) or an import (`from torch import softmax`, or an
  import renamed with `as`), is rejected, except your own function `softmax_rows`. Give any helper
  of yours a name without `softmax` in it, so the code reads clearly and the grader can tell your
  functions from the library's. The names `scaled_dot_product_attention` (as an attribute or
  import), `multi_head_attention_forward` and `MultiheadAttention` are rejected the same way. In
  non-export cells, write `F.scaled_dot_product_attention` with its `F.` in front.
- Every tensor you create inside an exported function passes `device=` (for example
  `torch.zeros(3, device=x.device)`), so your code runs on a GPU as well as on a CPU. This applies to
  `torch.tensor`, `zeros`, `ones`, `full` and `empty`.

**Data:** Jules Verne, "Master Zacharius" (1854), in the English translation printed in *A Winter
Amid the Ice, and Other Thrilling Stories*, Project Gutenberg eBook #28657, public domain in the
USA, <https://www.gutenberg.org/ebooks/28657>. It is the same story as last week. It is cut into
tokens with GPT-2's tokenizer through `tiktoken` (GPT-2's files are from OpenAI's GPT-2 release,
Modified MIT License, <https://github.com/openai/gpt-2>). The story ships inside `atelier`, so it
needs no download; `tiktoken` downloads GPT-2's files the first time you use them and caches them.

**Estimated time:**
- Work: 6-8 hours.
- `bench` (graded): about 1 minute for the training run.
  It trains a one-layer model of width 64 for 300 steps on windows of 32 tokens, on a laptop CPU.
  Expect a validation loss of about 1.64.
- `manufacture` (optional this week): a few minutes (about 4 on a laptop CPU). It trains a model of width
  256 for 600 steps on windows of 256 tokens. Run on a laptop CPU, it reached a
  validation loss of about 1.65.

**On Colab:** after the `--no-deps` install of the atelier wheel, run
`!pip install -q tiktoken regex` in a cell of its own, because the wheel route does not install
this week's two extra libraries.

**Check your work:** `uv run pytest projects/week07-attention-part-one`

**Submit:** push your `week07` branch, open a pull request into your own `main`, and paste the
pull request link into Canvas by Wednesday of week 8 at 11:59 pm, the night before the midterm
(week 8's Thursday). Your three written answers cover the leak into the future, scaling and softmax
saturation, and position (attention by itself does not know the order of the tokens), so they are
good midterm review.

**Grading (100 points)**

| Part | Points |
|---|---|
| Public tests (the checks on your pull request) | 30 |
| Additional grading tests | 30 |
| Code reading: shape comments, docstrings, type hints, the lecture examples reproduced at the top of each part | 25 |
| Written answers | 15 |
