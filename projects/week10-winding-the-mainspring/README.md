# Week 10 · The Mainspring Wound

*A letter, delivered to the atelier*

> Apprentice,
>
> The master tells me you have built a movement that ticks but keeps no time. A movement that
> keeps no time is a paperweight, however fine its parts.
>
> Wind it. Let it read the master's own story of Zacharius, the clockmaker of Geneva, and show
> me two things: that it grows less surprised by each page it reads, and that it is honest
> about the pages it has not read. Mark the hour when it begins to recite rather than
> understand.
>
> Wind it with your own hand. I will not have a spring I cannot inspect.
>
> — Madame Huguenin, La Chaux-de-Fonds

**Objectives**
- Paste your P9 model into Part A (see "Part A" below), so that this week trains your own
  movement.
- Build **cross-entropy** by hand. A model gives every token in the vocabulary a probability; the
  cross-entropy is the average of −ln p, where p is the probability it gave the token that really
  came next. Lower is better, and 0 means certain and right every time. It uses the natural log,
  so it is measured in nats. For one position where the model gave the right token probability
  1/4, the loss is ln 4 = 1.3863. Check your loss against `F.cross_entropy`.
- Read the loss as a **perplexity**, e^(cross-entropy): the number of equally likely tokens the
  model is, on average, torn between. The loss 1.3863 is a perplexity of 4. You write
  `perplexity`.
- Meet **entropy** (the average surprise of a source, measured with its own probabilities) and
  **KL divergence** (the extra surprise of measuring with the model's probabilities instead of
  the source's own: cross-entropy minus entropy) in the first lecture (Measuring Surprise) and
  in the notebook's "Words for this week" list, so you can say what the loss measures.
- Build **AdamW** by hand, from its pieces. **Momentum** keeps a running direction: each step it
  shrinks the old direction a little (× β, say 0.9), adds the new gradient, and moves the weight
  along the result. **Adam** keeps running averages of the gradient (m) and of its square (v),
  and steps by lr × m̂ / √v̂: the average gradient divided by its typical size. **Bias
  correction** fixes the first steps, when m and v are still near their starting value of 0: it
  divides m by 1 − β₁ᵗ and v by 1 − β₂ᵗ (t is the step number, and m̂, v̂ are the corrected
  values). With β₁ = 0.9 the first m is 0.1 × g, and dividing by 0.1 gives back g, so on the
  first step m̂/√v̂ = g/|g| = ±1 and the step is the learning rate in size (apart from the tiny ε
  that Adam adds to √v̂). **Weight decay** pulls every weight a little toward 0 each step;
  **AdamW** applies it on its own, separately from the gradient, so that Adam's scaling cannot
  weaken it. Take one weight θ = 1, gradient 0.5, learning rate 0.1 and decay 0.1. AdamW decays
  first: 1 − 0.1 × 0.1 × 1 = 0.99. On the first step m̂ = 0.5 and v̂ = 0.25, so the Adam step is
  0.1 × 0.5 / √0.25 = 0.1, and 0.99 − 0.1 = 0.89. Adam with the decay added to the gradient has
  g = 0.5 + 0.1 × 1 = 0.6, so m̂ = 0.6 and v̂ = 0.36, and the step is 0.1 × 0.6 / √0.36 = 0.1,
  which gives 1 − 0.1 = 0.9, as if there were no decay: on this first step, dividing by √v̂ scaled the decay away (on
  later steps it is weakened, most for weights with large gradients).
  Check yours against `torch.optim.AdamW`.
- Write the **training loop** of LLMFS 5.2: a step is one batch (compute the loss,
  backpropagate, and update the weights once) and an epoch is all the steps it takes to cover
  the training text once; every few steps the loop measures the loss on the training text and on **validation** text, the
  pages the model never trains on, and after each epoch it prints a sample. You write
  `evaluate_model`, `generate_and_print_sample` and `train_model_simple`.
- Pretrain your GPT on *Master Zacharius*, plot both losses, and find where the model starts to
  **overfit**: the training loss keeps falling while the validation loss stops falling or starts to rise, because the model
  is memorizing the pages instead of learning from them.
- Answer the three written questions in the notebook (after Lucien's way).

**Words you will meet:** `B` (batch), `T` (positions, `context_length`), `C` (width, `emb_dim`),
`V` (the vocabulary, `vocab_size`) and `N` (tokens in a stream).

**Before you start:** watch this week's three videos. Tuesday's exercise works the loss and
Adam's stride by hand and then in code; Thursday's walks through the loop before you start. The
notebook's small examples are the ones from the lectures, so you can check each step by hand
first.

**What's in the notebook:** Parts A-E: your P9 model, surprise (the loss and perplexity), Adam's
stride (`AdamW`), the loop, and the winding itself. Lucien's library versions
(`F.cross_entropy` and `torch.optim.AdamW`) and the written answers come after Part E. This week
the model trains, and week 11 builds on it: it samples with temperature and top-k, saves and
loads weights, and loads OpenAI's GPT-2 weights into this same model, so keep the names the
notebook gives you.

**Part A: paste your P9 model.** Copy the bodies of your P9 `causal_mask`, `masked_softmax`,
`dropout` and `MultiHeadAttention.forward`, then `LayerNorm.forward`, `GELU.forward`,
`FeedForward.forward`, `TransformerBlock.forward`, `GPTModel.forward`, `count_parameters` and
`generate_text_simple`, into Part A's cells. Every `__init__` is given, so the attribute names
stay the same for week 11.
- Part A carries no points in P10. The grader builds your loss, your loop and your optimizer
  around a correct reference GPT, so a bug in your P9 does not cost you points a second time.
- If P9 still fails tests, fix it first. Part E trains this model, so your own runs, the
  notebook's printed numbers and the public tests on your pull request all use the model you
  paste.
- One public test, `test_p9_model_ready`, runs your pasted model on week 9's small example, so a
  broken paste shows at once. It is not scored.

**Keep `F.cross_entropy`, `nn.CrossEntropyLoss`, `F.nll_loss`, `F.log_softmax`,
`torch.log_softmax` and every `torch.optim` optimizer out of the cells tagged `export`.** The
tests make those functions (and the step methods behind PyTorch's Adam, AdamW and SGD) raise an
error while your exported cells run, and they also read your exported code. Two things to know:
- `torch.logsumexp` and `torch.gather` are fine: `torch.logsumexp` is the shift-by-the-max trick
  from week 7, applied to the log of a softmax's denominator, and the lectures use it. The
  loss is −ln p(target) = logsumexp(logits) − logit[target], so `torch.logsumexp` gives the log of
  the denominator and `torch.gather` picks out the target's logit. The public
  tests do call `F.cross_entropy` and `torch.optim.AdamW` themselves, as references to check
  yours against.
- Exported cells import only `math`, `torch`, `torch.nn`, `matplotlib.pyplot` and `matplotlib.ticker`.

**About the � character.** The story uses curly quotes (“ ”), which GPT-2's tokenizer splits into
several pieces of bytes. A model that has trained only a little can write one piece without the
others, and a single piece of a character prints as �. It is not an error: it is the model
writing half a character. You will see a few in the early samples, and fewer as the loss falls.

**Data:** *Master Zacharius*, the story the course has used since week 6, comes with the
atelier (`atelier.datasets.master_zacharius()`): nothing to download. The notebook turns it
into tokens with GPT-2's tokenizer through `tiktoken` (GPT-2's files are from OpenAI's GPT-2
release, Modified MIT License, <https://github.com/openai/gpt-2>); `tiktoken` downloads those
files the first time you use them and caches them. The first 90% of the characters train the
model and the rest validate it.

**Estimated time:**
- Work: 8-10 hours.
- `bench` (graded): about 4 minutes for the whole notebook on a laptop CPU (measured at 3.73
  minutes on a plugged-in laptop; yours may be a little slower or faster). It trains a small GPT
  of 13 million parameters for 20 epochs on the story. No GPU is needed.
- `manufacture` (optional): the 124M-size model of the lectures, 10 epochs, on a free T4 (Google
  Colab first, Kaggle as a backup). The time is not measured yet; expect about 10 minutes on a
  T4, to be confirmed. A laptop CPU can run it, slowly: plugged in, ours took 26 minutes for the
  whole run (measured 2026-12-13), and on battery a step can take 10 seconds or more, so a GPU is
  the easier route. The run saves a checkpoint to
  the course cache after each epoch, so if Colab disconnects, run the same cell again and it
  resumes where it stopped. To start the run over from epoch 1, delete `week10-pretrain.pt` from
  the course cache (`~/.cache/comp4200`, or the folder `ATELIER_CACHE` names).

**On Colab:** after the `--no-deps` install of the atelier wheel, run
`!pip install -q tiktoken regex` in a cell of its own, because the wheel route does not install
this week's two extra libraries.

**Check your work:** `uv run pytest projects/week10-winding-the-mainspring`

**Submit:** this project is released on Thursday of week 10. Push your `week10` branch, open a
pull request into your own `main`, and paste the pull request link into Canvas by Wednesday of
week 11 at 11:59 pm. Work up to 48 hours late loses 20 points out of 100; after that it is not
accepted.

**Grading (100 points)**

| Part | Points |
|---|---|
| Public tests (the checks on your pull request) | 30 |
| Additional grading tests | 30 |
| Code reading: shape comments, docstrings, type hints, the reasons for the choices in your code | 25 |
| Written answers | 15 |
