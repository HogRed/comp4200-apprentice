# Week 13 · Proof III: The Obedient Movement

*A commission from Maître Girardet*

> Apprentice,
>
> The automata in this town write only what their cams were cut for. Yours has learned to write
> English and to judge a letter. Now make it obey: give it a written instruction, and let it
> answer, and then stop.
>
> Do it twice. Once by re-cutting every wheel, and once with a small key fitted to the movement
> you already have. Show me which is better, in numbers you measured, and keep the key small
> enough to carry home.
>
> — Maître Girardet, La Chaux-de-Fonds

**Words you will meet:** `B` (batch), `T` (positions), `C` (width, `emb_dim`), `V` (vocabulary),
`r` (the LoRA rank) and `alpha` (a number we choose; the adapter's output is multiplied by
alpha / r).

**Objectives**
- Paste your own movement into Part A (see "Part A" below), so that this week fine-tunes GPT-2
  inside it: the GPT model you built in week 9 and carried through week 11, week 11's `generate` and
  GPT-2 weight loading, week 10's training loop, week 12's `count_trainable`, and the helpers they
  use (loss over a loader, evaluation, sampling).
- Teach GPT-2 to follow orders by **instruction fine-tuning**: training a pretrained model on
  examples that pair a written instruction with the response we want, using week 10's next-token
  loss.
- Format each example in LLMFS's version of the Alpaca template (LLMFS: Raschka, *Build a Large
  Language Model (From Scratch)*, chapter 7). The **prompt** is everything the model is given: a
  fixed preamble, the instruction, an optional input, and the line `### Response:`. The
  **response** is the answer after it. The entry about the misspelled "Ocassion" is 49 prompt
  tokens and 8 answer tokens.
- Drop repeated prompts and split what is left. 1,100 entries become 1,075, cut in file order into
  913 training, 107 test and 55 validation entries.
- Batch examples of different lengths. **Padding** fills short rows with GPT-2's end-of-text token
  (50256, written E here) so a batch is a rectangle. The **ignore index**, −100, is a target that
  the loss skips. Take the items `[0, 1, 2, 3, 4]`, `[5, 6]` and `[7, 8, 9]`. Pad every row with E to
  the longest length + 1 (here 6), then drop the first column, because each target is the next
  token. Keep the first E in each row and turn every later one into −100. The targets are
  `[1, 2, 3, 4, E]`, `[6, E, −100, −100, −100]` and `[8, 9, E, −100, −100]`: each row keeps
  exactly one E, the lesson that teaches the model to stop.
- Hide the prompt when you measure. A **prompt mask** sets the prompt's targets to −100 too, so the
  loss scores the answer only. With a 3-token prompt, the first row becomes
  `[−100, −100, 3, 4, E]`.
- Rewrite P10's loss so it skips −100. Losses of 2.1269 and 0.1269 average 1.1269; a third row of
  0.1269 makes the mean 0.7936; give that row the target −100 and the mean is 1.1269 again.
- Build **LoRA** (low-rank adaptation) by hand: freeze a weight W and learn its change as the
  product of two thin matrices, A and B, called the **adapter**. With x = [1, 2] and
  W = [[1, 2], [3, 4]], the plain layer gives [1·1 + 2·2, 1·3 + 2·4] = [5, 11]. The adapter adds
  x A B, multiplied by a scale alpha / r, where alpha is a number we choose (here alpha = 2 and
  r = 1, so the scale is 2). While B is zero it adds nothing, so the output stays [5, 11]. With
  A = [[1], [1]] and B = [[0.5, −0.5]]: x A = [3], x A B = [1.5, −1.5], times 2 is [3, −3], and
  [5, 11] + [3, −3] = [8, 8].
- Say why a thin key might be enough. The **rank** of a matrix is the largest number of rows you
  can pick so that none of the picked rows can be built by scaling and adding the other picked
  ones. **SVD** (singular value decomposition) writes any matrix as a sum of rank-1 pieces, largest
  first. A rank-1 piece is one column times one row. Keeping the first r pieces gives a rank-r copy,
  which is what A times B can hold, so SVD shows how much of a change a thin key can keep.
- **Merge** the adapter: add its change into W, leaving one plain layer. Here
  A B = [[0.5, −0.5], [0.5, −0.5]]. PyTorch stores W as (out, in), so transpose A B, then multiply
  by the scale 2: the change is [[1, 1], [−1, −1]]. So W' = [[2, 3], [2, 3]], and x = [1, 2] still
  gives [8, 8].
- Fine-tune GPT-2 twice, once with all 124,439,808 weights training and once with LoRA's 3,470,608
  (2.79%), and compare them. Grade their answers yourself.
- Answer the three written questions in the notebook (after Lucien's way).

**Before you start:** watch this week's three videos. Tuesday's exercise does the batching by hand:
the template, the three-item grid, the −100 losses and the prompt mask. Thursday's does one LoRA
layer by hand: rank, SVD, the [5, 11] and [8, 8] example, the merge and the parameter count. The
notebook's small examples are the ones from the lectures, so you can check each step by hand first.

**What's in the notebook:** Parts A-F: your movement, the instructions (format, repeats, split),
masked batching (the batch, the loss, the answer-only loss), obeying (getting the answer out, and
`chat`), a small key (LoRA: the layer, wrapping, merging, saving), and Part F, given, where GPT-2 is
fine-tuned twice and compared. Lucien's library version, with `peft` (Hugging Face's library of
ready-made adapters, LoRA included), and the written answers come after Part F.

**Part A: paste your code from P10, P11 and P12.** Part A's first cell lists every body to copy. The
GPT model began in week 9; copy it from your P11 notebook, where it is complete.
Copy the helpers these pieces use too (loss over a loader, evaluation, sampling). Every `__init__` is given, so the attribute names are the ones the later parts use. P10/P11's
`calc_loss_batch` is **not** pasted: it looks up each target's log-probability by index, and −100 is
not an index into the vocabulary. Part C rewrites it.
- Part A carries no points in P13. The grader runs your week 13 code around correct reference
  versions, so a bug in an earlier week's code does not cost you points a second time.
- If P11 still fails tests, fix it first. Part F runs GPT-2 through this code, so your own runs,
  the notebook's printed numbers and the public tests on your pull request all use the code you
  paste.
- One public test, `test_p11_ready`, runs your pasted model on a pocket GPT-2 (the same
  architecture with a tiny config, so the test runs in seconds) and holds it to a reference, so a
  broken paste shows at once. It is not scored.

**Keep `peft`, `loralib`, `torch.nn.utils.parametrize` and `pad_sequence` out of the cells tagged
`export`.** The grading tests (not the public ones on your pull request) read your exported code for
them. They do the LoRA or padding work for you, and this week you build both by hand. Things to
know:
- `F.cross_entropy` (as a check), `torch.nn.init.kaiming_uniform_` and `torch.optim.AdamW` are fine.
- Exported cells import only `json`, `math`, `time`, `tiktoken`, `torch`, `torch.nn`,
  `torch.nn.functional`, `torch.utils.data`'s `Dataset` and `DataLoader`, and
  `matplotlib.pyplot`, all in the notebook's first code cell. The one exception is given to you:
  `plot_losses` imports `matplotlib.ticker` (and `matplotlib.pyplot` again) inside itself.

**Data and weights:**
- **The instruction file**: `instruction-data.json`, 1,100 entries, each with an instruction, an
  input (often empty) and an output. The first run downloads it (about 200 kB) to the course cache
  (`~/.cache/comp4200`, or the folder `ATELIER_CACHE` names) and checks its SHA-256; later runs
  read the cached copy. It comes from Sebastian Raschka's *LLMs-from-scratch* repository,
  <https://github.com/rasbt/LLMs-from-scratch>, under the Apache License 2.0
  (<https://www.apache.org/licenses/LICENSE-2.0>).
- **GPT-2's weights**: bench uses `gpt2-124M.pt`. If week 11 left it in your course cache, Part F
  reads that copy; otherwise **the first run downloads about 500 MB**. Manufacture uses GPT-2 355M
  and **downloads about 1.4 GB**. Both are OpenAI's GPT-2 (Modified MIT License,
  <https://github.com/openai/gpt-2>), converted by the course into one PyTorch file each.
- Every test runs without any download. Parts A-E need the dataset but not GPT-2.

**Estimated time:**
- Work: 8-10 hours.
- `bench` (graded): about 8 minutes for the whole notebook on a laptop CPU, not counting the
  downloads (7.6 minutes measured on the instructor's laptop, plugged in, 2026-12-18; a slower or
  busier machine, or one on battery, can take much longer). It fine-tunes GPT-2 124M twice, each
  time for 1 epoch on the first 200 training entries in batches of 8 (25 steps), and answers 10 test
  prompts with each run. No GPU is needed. Expect short answers that stop, and expect many of them
  to be wrong: 200 examples teach the form before the content.
- `manufacture` (optional, on a free T4: Google Colab first, Kaggle as a backup): GPT-2 355M, 2
  epochs on all 913 training entries for each run, and all 107 test prompts answered by both. We
  expect about 20 minutes on a T4 and have set aside 45. Those minutes are **estimates**: this mode
  has been run from start to finish only on the instructor's laptop CPU, where it took 129 minutes
  (plugged in, 2026-12-18). In that run the loss on the validation answers fell from 2.88 to 1.04
  with full fine-tuning and to 1.06 with LoRA; on the test answers the two ended at 1.17 and 1.21.
  LoRA's learning rate is the one chosen on bench. It trained the larger model steadily, but we
  tried no other rate there, so a better one may exist.

**On Colab:** after the `--no-deps` install of the atelier wheel, run
`!pip install -q tiktoken regex` in a cell of its own, as in weeks 10 and 11.

**Carry the key home.** A manufacture run saves its LoRA adapter after every epoch as
`week13-lora-355M.pt`, about 32 MB, where the whole model would be 1.42 GB. To chat with it on your
laptop:
1. On Colab, run Part F through run 2, then download the file in a new cell:
   `from google.colab import files; files.download(str(adapter_path))`. Do it before you close
   the tab: Colab deletes the file when the session ends, unless `ATELIER_CACHE` points at your
   Google Drive.
2. On your laptop, put the file in your course cache folder.
3. Run the notebook's cells through Part E (bench mode is fine), then this in a new cell. The first
   time, it downloads GPT-2 355M (about 1.4 GB):

   ```python
   big = GPTModel(get_config("week13", "manufacture")["model"])
   load_weights_into_gpt(big, torch.load(checkpoints.fetch("gpt2-355M.pt"), weights_only=True))
   key = torch.load(checkpoints.cache_dir() / "week13-lora-355M.pt", weights_only=True)
   obedient = merge_lora(load_lora(big, key))
   print(chat(obedient, gpt2, "What is the capital of Italy?"))
   ```

On a CPU the larger model writes slowly; pass `max_new_tokens=48` for shorter waits. A bench run
saves its own adapter the same way, as `week13-lora-124M.pt`.

**Check your work:** `uv run pytest projects/week13-a-machine-that-obeys`

**Submit:** this project is released on Thursday of week 13. Push your `week13` branch, open a
pull request into your own `main`, and paste the pull request link into Canvas by Wednesday of
week 14 at 11:59 pm. Work up to 48 hours late loses 20 points out of 100; after that it is not
accepted.

**Grading (100 points)**

| Part | Points |
|---|---|
| Public tests (the checks on your pull request) | 30 |
| Additional grading tests | 30 |
| Code reading: shape comments, docstrings, type hints, the reasons for the choices in your code | 25 |
| Written answers | 15 |

The code-reading points for *reasons* come only from your own comments at the lines that need them:
in `custom_collate_fn`, why the pads are found by length and why the prompt mask stops at
`prompt_len - 2`; in `LoRALayer`, why B starts at zero, why A does not, and why the scale is
alpha / rank; and in `merge_lora`, why the transpose is needed and why the merged weight is a new
tensor. The starter's docstrings leave these reasons to you, and the notebook's text in Parts C and E
gives them too, so write them in your own words: copying a docstring or the notebook's text
earns nothing. Neither does a comment that repeats what the line does; say why.
