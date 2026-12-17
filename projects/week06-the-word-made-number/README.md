# Week 6 · The Code Book

*A letter, delivered to the atelier*

> Apprentice,
>
> The Federal Council means to carry the telegraph across the cantons, and I am charged with its
> code book. Every signal on the wire is paid for by the sender, so a common word must travel as a
> single sign. Yet a rare name, a sum, a foreign word must still go through, spelled out piece by
> piece if need be. The book may never refuse a message.
>
> I do not wish to choose the entries by taste. Build the book from the dispatches themselves:
> whatever two signs travel together most often, join them into one, and join again. I enclose a
> long text to practise on.
>
> A foreign company has already compiled such a book, fifty thousand entries and more. If our wires
> are ever joined to theirs, your machine must read their book and encode a message exactly as
> their clerks would, sign for sign. And my clerks will feed the machine in strips of so many signs
> at a time: show them how to cut the strips so that every sign is followed by the one after it.
>
> — A. Brandt, Federal Post Office, Bern

**Objectives**
- Split text into **chunks** (roughly words, each with its leading space) using GPT-2's regular
  expression, a text pattern run with the `regex` library. Then count the neighbouring pairs of
  **bytes** inside each chunk. A byte is a whole number from 0 to 255; UTF-8 writes every character
  as one to four of them. Pairs are counted only inside a chunk, so a merge never joins the end of
  one word to the start of the next.
- Train your own **byte-pair encoding (BPE)** code book on Verne's story. Each **merge** joins the
  two neighbours that occur together most often into one new **token** (one unit the model reads,
  with a whole-number id). Then count the pairs again with the new token in place, and repeat until
  the book has the size you asked for. The **rank** of a merge is its position in the order
  learned, and the **vocabulary** is the set of all tokens the book knows. Check your book against
  `tiktoken`, OpenAI's tokenizer library, which includes a small reference trainer: merge for merge.
- Write the encoder and decoder for any such book, then load GPT-2's own 50,257-entry book (256
  single bytes + 50,000 merges + 1 end-of-text marker) and encode the whole story token for token
  as `tiktoken` does.
- Cut the token stream into windows with a `Dataset` and a `DataLoader`. Each window gives an input
  of `context` tokens and a target that is the same tokens moved one place to the right, so each
  target token is the token that follows the input token in the same position. Example: stream
  `[5, 9, 2, 7]`, context 2, stride 1 gives input `[5, 9]` → target `[9, 2]`, then input `[9, 2]` →
  target `[2, 7]`. The **context** is how many tokens one window holds, and the **stride** is how
  far the next window starts after the last. Windows overlap when the stride is smaller than the
  context.
- Build the **embedding** module that turns token ids into vectors: a table with one learned row
  per token, plus a table with one row per position. For each token, look up its token row and the
  row for its position, and add the two, so a batch of ids shaped `(B, T)` becomes vectors shaped
  `(B, T, C)`. GPT models start with this layer, and the GPT you build in week 9 starts with one
  too.
- Answer the three written questions at the end of the notebook (after Part F).

**Words you will meet:** the shape letters `B` (batch), `T` (positions in a window), `C` (embedding
width), `V` (vocabulary size), and `N` (length of a token stream).

**Before you start:** watch this week's three videos, one for each lecture deck. Tuesday's exercise trains a byte-pair book by
hand on a few words, and Thursday's cuts windows and looks up embedding rows. The notebook's small
examples are the ones from the lectures, so you can check each step on paper first.

**What's in the notebook:** Parts A–F build the code book: chunks and pairs, training, encoding and
decoding, GPT-2's foreign book, windows, and embedding tables. Lucien's library version and the
written answers come after Part F. **Keep `import tiktoken` out of the cells tagged `export`**; the
tests load your exports without it, and Part D imports it in an ordinary cell.

**Data:** Jules Verne, "Master Zacharius" (1854), in the English translation printed in *A Winter
Amid the Ice, and Other Thrilling Stories*, Project Gutenberg eBook #28657, public domain in the
USA, <https://www.gutenberg.org/ebooks/28657>. GPT-2's BPE files come from OpenAI's GPT-2 release
(Modified MIT License), <https://github.com/openai/gpt-2>, and are fetched and checked by
`tiktoken`. The story ships inside `atelier`, so it needs no download. `tiktoken` downloads GPT-2's
files the first time you use them and caches them.

**Estimated time:**
- Work: 6–8 hours.
- `bench` (graded): about 3 minutes for the whole notebook on a laptop CPU or under the test
  runner. The instructor's laptop took 81 seconds while busy with other work. The first load of
  GPT-2's table takes a few seconds, then it is cached.
- `manufacture` (optional this week): about 5 minutes. It trains a 4,096-entry book and builds a
  GPT-2-sized embedding, and measured 149 seconds on a laptop CPU, so a free Colab session finishes
  well inside its limits. No GPU is needed.

**On Colab:** after the `--no-deps` install of the atelier wheel, run
`!pip install -q tiktoken regex` in a cell of its own, because the wheel route does not install
this week's two extra libraries.

**Check your work:** `uv run pytest projects/week06-the-word-made-number`

**Submit:** push your `week06` branch, open a pull request into your own `main`, and paste the
pull request link into Canvas by Wednesday at 11:59 pm.

**Grading (100 points)**

| Part | Points |
|---|---|
| Public tests (the checks on your pull request) | 30 |
| Additional grading tests | 30 |
| Code reading: shape comments, docstrings, type hints, the lecture examples reproduced at the top of each part | 25 |
| Written answers | 15 |
