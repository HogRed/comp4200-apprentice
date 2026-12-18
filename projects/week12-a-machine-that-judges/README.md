# Week 12 · The Sorting Office

*A letter, delivered to the atelier*

> Apprentice,
>
> The new telegraph wire into Bern brings the post office more paper than it can read. Half of it
> is hawkers' circulars: prizes, cures, "reply at once". The clerks lose an hour a day throwing
> them out, and once a week they throw out a real letter with them.
>
> You will practise on a modern stand-in, text messages that people kept and labelled. Teach your
> movement to sort them. Show me how often it is right, and then show me which mistakes it makes,
> because a lost letter costs me more than a stray circular.
>
> — A. Brandt, Federal Post Office, Bern

**Words you will meet:** `B` (batch), `T` (positions), `C` (width, `emb_dim`) and `K` (classes,
here 2). The head's weight is (K, C), one row per class, and the model's output is (B, T, K).

**Objectives**
- Paste your P11 model and weight loader into Part A (see "Part A" below), so that this week
  judges with GPT-2 inside your own movement.
- Turn GPT-2 into a judge by **classification fine-tuning**: training a pretrained model to answer
  with one label from a fixed set instead of the next token. Here there are two labels: **ham**
  (a real message, 0) and **spam** (1).
- Prepare the letters: read the SMS Spam Collection, drop its exact duplicates (a copy in training
  and another in the test set would flatter the score), balance the two classes and split them.
  5,574 messages become 5,171 distinct ones; balance them by keeping all 653 spam messages and
  a random 653 of the 4,518 ham (5,171 − 653), so 653 ham + 653 spam = 1,306, cut 70 / 10 / 20
  into 914 training, 130 validation and 262 test messages.
- Pad each batch: **padding** fills short messages with a pad token (GPT-2's 50256) so a batch is
  a rectangle, and a message's **length** is its number of real tokens. "Win cash now", "See you at
  six?" and "Call me" are 3, 5 and 2 tokens; padded to 5, the first becomes
  `[16643, 5003, 783, 50256, 50256]`, and the lengths `[3, 5, 2]` say where each really ends.
- Replace the **head**, the model's last layer, which turns each position's C numbers into scores
  (called **logits**). Week 11's head scored 50,257 tokens; the judge's scores two classes, so it
  becomes `nn.Linear(768, 2)`. By hand with C = 2: h = [1, 2] and W = [[0.5, −1], [1, 0.5]] (row 0
  ham, row 1 spam) give the logits [−1.5, 2.0], so the message is spam.
- Read each message's **last real token**, its final token before the padding, at index
  length − 1. In a causal model each position attends only to itself and earlier positions. The
  pads come after the last real token, so that position has read the whole message and none of
  the padding. The very last position usually sits on a pad; it is the choice of the book this
  week follows (LLMFS: Raschka, *Build a Large Language Model (From Scratch)*, chapter 6). Lengths
  [3, 5, 2] give positions [2, 4, 1], which you pick from a (B, T, K) batch with `torch.gather`.
- **Freeze** most of the movement: a frozen parameter (`requires_grad_(False)`) gets no gradient,
  so it never trains. Freeze everything, then put in the new head (a freshly built layer has
  `requires_grad` on, so it trains). Then unfreeze the last transformer block and `final_norm`.
  The new head (1,538), the last block (7,087,872) and `final_norm` (1,536) make 7,090,946 of
  GPT-2's 124,441,346 parameters that train, 5.70%.
- Write the classification loss, accuracy over a loader, and LLMFS 6.7's training loop. The loss
  is cross-entropy at the last real token: −log softmax(logits)[true class] =
  log(e^−1.5 + e^2.0) − logit[true class], and log(e^−1.5 + e^2.0) = 2.0298, so [−1.5, 2.0] costs
  2.0298 − 2.0 = 0.0298 if the message is spam and 2.0298 − (−1.5) = 3.5298 if it is ham.
- Judge the judge. **Accuracy** is the share of messages labelled correctly. A **confusion
  matrix** counts each pair (true class, predicted class): rows are the true class, columns the
  predicted one. With spam as the *positive* class, **precision** is the share of messages called
  spam that are spam, and **recall** is the share of spam caught. Ten messages give
  [[5, 1], [2, 2]] (5 ham called ham, 1 ham called spam, 2 spam called ham, 2 spam called spam):
  accuracy (5 + 2)/10 = 0.7, precision 2/(2 + 1) = 0.6667, recall 2/(2 + 2) = 0.5.
- Run your judge on GPT-2, then the book's way beside it (reading the last *position*, usually a
  pad), and compare the two.
- Answer the three written questions in the notebook (after Lucien's way).

**Before you start:** watch this week's three videos. Tuesday's exercise sorts the post by hand:
the file read and split, the three-message padding grid and `gather`, the head's logits and both
losses on paper, and the ten-message confusion matrix. Thursday's freezes a tiny model, counts
GPT-2's trainable parameters from its config, swaps the head on a tiny `GPTModel` and takes one
training step: the steps the project then does on GPT-2. The notebook's small examples are the
ones from the lectures, so you can check each step by hand first.

**What's in the notebook:** Parts A-F: your P11 movement, the letters (reading, de-duplicating,
balancing, splitting and padding), a judge's head (the head, the last real token and freezing),
training the judge (loss, accuracy and the loop), judging the judge (the confusion matrix,
precision and recall), and Part F, given, where GPT-2 judges, once our way and once the book's.
Lucien's library version (`torch.bincount`) and the written answers come after Part F.

**Part A: paste your P11 code.** Copy the bodies of your `causal_mask`, `masked_softmax`,
`dropout`, `MultiHeadAttention.forward`, `LayerNorm.forward`, `GELU.forward`,
`FeedForward.forward`, `TransformerBlock.forward`, `GPTModel.forward`, `assign` and
`load_weights_into_gpt` into Part A's cells. Every `__init__` is given, so the attribute names
(`trf_blocks`, `final_norm`, `out_head`) are the ones Part C freezes and replaces. P10's
`calc_loss_batch`, `calc_loss_loader` and `evaluate_model` are **not** pasted: they scored the next
token, and Part D rewrites them to score a message's class.
- Part A carries no points in P12. The grader runs your week 12 code around a correct reference
  model and loader, so a bug in P11 does not cost you points a second time.
- If P11 still fails tests, fix it first. Part F runs GPT-2 through this code, so your own runs,
  the notebook's printed numbers and the public tests on your pull request all use the code you
  paste.
- One public test, `test_p11_ready`, runs your pasted model on a pocket GPT-2 (the same
  architecture with a tiny config, so the test runs in seconds), holds its logits to
  a reference forward pass, and loads random GPT-2-shaped weights with your loader, so a broken
  paste shows at once. It is not scored.

**Keep `sklearn`, `pandas`, `torchmetrics`, any `import` of a `confusion_matrix`, and `bincount`
(as `torch.bincount` or a tensor's `.bincount()`) out of the cells tagged `export`.** The grading
tests (not the public ones on your pull request) make `torch.bincount` and `Tensor.bincount` raise
an error while your exported cells run, and they also read your exported code. Things to know:
- `torch.gather`, `F.cross_entropy` and `torch.optim.AdamW` are fine. Your own
  `def confusion_matrix` is the point: build it from comparisons or a loop.
- `last_token_logits` is taught with `gather`; plain indexing,
  `logits[torch.arange(B), lengths - 1]`, is accepted too.
- Exported cells import only `math`, `random`, `tiktoken`, `torch`, `torch.nn`,
  `torch.nn.functional` and `torch.utils.data`'s `Dataset`, all in the notebook's first cell.

**Data and weights:**
- **The SMS Spam Collection**: 5,574 English text messages, each labelled ham or spam. The first
  run downloads it (a zip of about 200 kB) to the course cache (`~/.cache/comp4200`, or the folder
  `ATELIER_CACHE` names) and checks its SHA-256; later runs read the cached copy. A fair warning:
  some of the spam is crude. The notebook prints only counts and two clean messages, but if you
  open the file you will meet it.
  - Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection [Dataset]. UCI Machine Learning
    Repository, <https://doi.org/10.24432/C5CC84>. Licensed CC BY 4.0
    (<https://creativecommons.org/licenses/by/4.0/>).
  - It was introduced in Almeida, T. A., Gómez Hidalgo, J. M. & Yamakami, A. (2011). Contributions
    to the study of SMS spam filtering: new collection and results. *Proceedings of the 11th ACM
    Symposium on Document Engineering (DocEng '11)*, <https://doi.org/10.1145/2034691.2034742>.
- **GPT-2's weights**, as in week 11: if week 11 left `gpt2-124M.pt` in your course cache, Part F
  reads that copy; otherwise **the first run downloads about 500 MB** (498 MB, decimal). The file
  is OpenAI's GPT-2 124M (Modified MIT License, <https://github.com/openai/gpt-2>), converted by
  the course into one PyTorch file.
- Every test runs without either download. Parts A-E need the dataset but not GPT-2.

**Estimated time:**
- Work: 8-10 hours.
- `bench` (graded): about 4 minutes for the whole notebook on a laptop CPU, not counting the
  downloads (3.9 minutes measured on the instructor's laptop, plugged in, 2026-12-17). It
  fine-tunes GPT-2 twice, once reading each message's last real token and once the book's way, at
  the last position: each run is 1 epoch on the 914 training messages in batches of 8 (114 full
  batches; the last 2 messages are dropped by `drop_last`), every message padded or cut to 64
  tokens.
  No GPU is needed.
- `manufacture` (optional): 5 epochs, every message padded to the longest training message, both
  runs. On the instructor's laptop CPU (plugged in, 2026-12-17) the two runs took 12.7 and 12.4
  minutes, judging included, so a laptop or a free T4 (Google Colab first, Kaggle as a backup)
  fits it in one sitting. Nothing is saved between runs.

**On Colab:** after the `--no-deps` install of the atelier wheel, run
`!pip install -q tiktoken regex` in a cell of its own, as in weeks 10 and 11.

**Check your work:** `uv run pytest projects/week12-a-machine-that-judges`

**Submit:** this project is released on Thursday of week 12. Push your `week12` branch, open a
pull request into your own `main`, and paste the pull request link into Canvas by Wednesday of
week 13 at 11:59 pm. Work up to 48 hours late loses 20 points out of 100; after that it is not
accepted.

**Grading (100 points)**

| Part | Points |
|---|---|
| Public tests (the checks on your pull request) | 30 |
| Additional grading tests | 30 |
| Code reading: shape comments, docstrings, type hints, the reasons for the choices in your code | 25 |
| Written answers | 15 |

The code-reading points for *reasons* come only from your own comments at the lines that need
them: why `last_token_logits` reads the last real token and not the last position, why the
`gather` index has the shape it has, what still trains after the freezing lines in
`make_classifier` (and why the new head trains), and why precision reads the predicted column
of the confusion matrix and recall the true row. The starter's
docstrings leave these reasons out on purpose, so they are yours to write. A comment that repeats
what the line does earns nothing; say why.
