# Week 11 · The Borrowed Movement

*A letter, delivered to the atelier*

> Apprentice,
>
> The Observatory keeps a movement regulated in Geneva by other hands, finer than any of us will
> cut this winter. It is not ours to copy. It is ours to read.
>
> The master says your case is cut to the same calibre. Set the Geneva movement in it, wheel by
> wheel, and show me it keeps the same time in your case as in its own. Then teach it a
> temperament: steady when I ask for steadiness, lively when I ask for life.
>
> Mind the wheels that fit either way round. They are the ones that lie.
>
> — Céleste, Geneva Observatory

**Objectives**
- Paste your P9 model and your P10 loss, evaluation and sample code into Part A (see "Part A"
  below), so that this week runs GPT-2 inside your own movement.
- Choose the next token by **sampling**: draw it at random, each token with the probability the
  model gave it, instead of always taking the top score (greedy decoding, which loops). You write
  the draw by hand with the **inverse CDF**: lay the probabilities end to end on a ruler from 0 to
  1 and see where a uniform random number lands. For p = [0.5, 0.3, 0.2] the ruler is cut at 0.5
  and 0.8, so u = 0.62 picks token 1.
- Set the draw's **temperature** T: divide the scores (logits) by T before the softmax. T below 1
  sharpens the probabilities (steadier text), T above 1 flattens them (livelier text). For the
  scores [2, 1, 0], T = 1 gives [0.6652, 0.2447, 0.0900] and T = 0.5 gives
  [0.8668, 0.1173, 0.0159].
- Narrow it with **top-k**: keep the k highest scores and give every other token −∞, so it can
  never be drawn. For [2, 1, 0, −1] and k = 2 the probabilities are [0.7311, 0.2689, 0, 0].
- Keep your work: a **state dict** is a model's (or an optimizer's) numbers in a dictionary keyed
  by name, and a **checkpoint** is a saved file of state dicts, enough to restore a model or
  resume training. You write `save_checkpoint` and `load_checkpoint`.
- Load OpenAI's GPT-2 weights into your own `GPTModel`, wheel by wheel. GPT-2 stores each weight
  matrix the other way round from `nn.Linear`, so every matrix goes in **transposed** (rows and
  columns swapped: Wᵀ[i, j] = W[j, i]). GPT-2 also uses one matrix for both the token embedding
  and the output head, called **weight tying**; tied, your model holds 124,439,808 parameters,
  GPT-2's count.
- Write a steadier training loop (LLMFS appendix D). **Warmup** raises the learning rate from
  small to its peak over the first steps; **cosine decay** then lowers it along half a cosine wave
  to a minimum; **gradient clipping** shrinks all the gradients together when their combined
  length is above a limit (gradients [3] and [4] have length 5; clipped to 1 they become [0.6]
  and [0.8]). You write `lr_at_step`, `clip_grad_norm` and `train_model`.
- Run GPT-2 in your model, check it against the recorded reference outputs, sample from it at
  three temperaments, score it on *Master Zacharius* beside your P10 model's 5.838, and fine-tune
  it on the story.
- Answer the three written questions in the notebook (after Lucien's way).

**Words you will meet:** `B` (batch), `T` (positions, `context_length`), `C` (width, `emb_dim`),
`V` (the vocabulary, `vocab_size`) and `H` (heads). One letter does two jobs: in shape comments
and code, `T` is the number of positions; in the prose about sampling, as in the temperature
bullet above, T is the temperature.

**Before you start:** watch this week's three videos. Tuesday's exercise works sampling,
temperature and top-k by hand and then in code, and ends by sampling from a small bigram model of
the story. Thursday's works saving and loading a model with its optimizer, the warmup-and-cosine
schedule and clipping, and splitting one tiny c_attn: the steps before loading GPT-2, which the
project does. The notebook's small examples are the ones from the lectures, so you can check each
step by hand first.

**What's in the notebook:** Parts A-F: your P9 and P10 code, temperament (sampling, temperature
and top-k), keeping (checkpoints), the borrowed movement (GPT-2's weights), a steadier wind (the
schedule and clipping), and Part F, given, where GPT-2 speaks and is fine-tuned. Lucien's library
versions (`torch.multinomial` and `torch.nn.utils.clip_grad_norm_`) and the written answers come
after Part F.

**Part A: paste your P9 and P10 code.** Copy the bodies of your P9 `causal_mask`,
`masked_softmax`, `dropout`, `MultiHeadAttention.forward`, `LayerNorm.forward`, `GELU.forward`,
`FeedForward.forward`, `TransformerBlock.forward`, `GPTModel.forward`, `count_parameters` and
`generate_text_simple`, then your P10 `calc_loss_batch`, `calc_loss_loader`, `perplexity`,
`evaluate_model` and `generate_and_print_sample`, into Part A's cells. Every `__init__` is given,
so the attribute names are the ones GPT-2's weights load into.
- Part A carries no points in P11. The grader runs your week 11 code around a correct reference
  GPT, `generate_text_simple`, loss, evaluation and sample printer, so a bug in P9 or P10 does
  not cost you points a second time.
- If P9 or P10 still fails tests, fix it first. Part F runs GPT-2 through this code, so your own
  runs, the notebook's printed numbers and the public tests on your pull request all use the code
  you paste.
- One public test, `test_p10_ready`, runs your pasted code on week 9's and week 10's small
  examples and holds your model's logits to a reference forward pass with the same weights, so a
  broken paste shows at once. It is not scored.

**Keep `torch.multinomial`, `torch.distributions`, `transformers`, `strict=False` and PyTorch's
clipping functions (`torch.nn.utils.clip_grad_norm_` and the rest of `torch.nn.utils` and
`torch.nn.utils.clip_grad`) out of the cells tagged `export`.** `torch.norm`, `vector_norm` and
`torch.optim.lr_scheduler` are out too. The grading tests (not the public ones on your pull
request) make the sampling and clipping functions raise an error while your exported cells run,
and they also read your exported code. Things to know:
- `torch.softmax`, `torch.topk`, `torch.cumsum` and `torch.optim.AdamW` are fine. The public
  tests call `clip_grad_norm_` themselves, as a reference to check yours against.
- **Pass `weights_only=True` to `torch.load` by name.** It is PyTorch's default today, but a
  default can change, and a `.pt` file loaded without it can run code. A test checks that you
  pass it.
- Exported cells import only `math`, `collections.abc`'s `Iterable`, `pathlib`'s `Path`,
  `tiktoken`, `torch` and `torch.nn` (all in the notebook's first cell, for the type hints), plus
  `matplotlib.pyplot` and `matplotlib.ticker` inside the given `plot_losses`.

**Data and weights:** *Master Zacharius* comes with the atelier, as in week 10. Part F needs
GPT-2's weights: **the first run downloads about 500 MB** (498 MB, decimal) to the course cache
(`~/.cache/comp4200`, or the folder `ATELIER_CACHE` names) and checks its SHA-256; later runs read
the cached copy. The file is OpenAI's GPT-2 124M (Modified MIT License,
<https://github.com/openai/gpt-2>), converted by the course into one PyTorch file. Make sure you
have the space and a good connection before the first run. Parts A-E and every test run without
it.

**Estimated time:**
- Work: 8-10 hours.
- `bench` (graded): about 3 minutes for the whole notebook on a laptop CPU, not counting the
  download (2.8 minutes on the instructor's laptop, plugged in). It samples from GPT-2 and fine-tunes it for 16 steps on the
  first 32 windows of the story. No GPU is needed.
- `manufacture` (optional): 3 epochs over all 65 windows on a free T4 (Google Colab first, Kaggle
  as a backup), about 2 minutes, the GPT-2 download included (1.6 minutes on the instructor's
  T4 run). It saves the
  fine-tuned model to `week11-finetuned.pt` in the course cache and checks that it reloads.

**On Colab:** after the `--no-deps` install of the atelier wheel, run
`!pip install -q tiktoken regex` in a cell of its own, as in week 10.

**Check your work:** `uv run pytest projects/week11-temperament`

**Submit:** this project is released on Thursday of week 11. Push your `week11` branch, open a
pull request into your own `main`, and paste the pull request link into Canvas by Wednesday of
week 12 at 11:59 pm. Work up to 48 hours late loses 20 points out of 100; after that it is not
accepted.

**Grading (100 points)**

| Part | Points |
|---|---|
| Public tests (the checks on your pull request) | 30 |
| Additional grading tests | 30 |
| Code reading: shape comments, docstrings, type hints, the reasons for the choices in your code | 25 |
| Written answers | 15 |

The code-reading points for *reasons* come only from your own comments at the lines that need
them: why each GPT-2 matrix goes in transposed, why c_attn's three cuts come in that order, what
each branch of `lr_at_step` gives step by step, and why `generate` scales the logits and draws u
on the CPU. The starter's docstrings leave these reasons out on purpose, so they are yours to
write. A comment that repeats what the line does earns nothing; say why.
