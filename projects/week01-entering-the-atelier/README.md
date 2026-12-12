# Week 1 · The Ledger Reader

*A letter, delivered to the atelier*

> Apprentice,
>
> I keep the order books at the watch-case depot. Last winter my clerk built me a machine,
> written in NumPy, that reads the handwritten figures in my ledgers. It works, most days.
> It is slow, it breaks when anyone touches it, and nobody can tell me whether its sums
> are right.
>
> Maître Girardet tells me you can rebuild it in better brass. I want the same mechanism,
> with every gear checked. Show me that each part does what it claims, and I will trust it
> with my books.
>
> — Mme É. Huguenin, at the case depot

**Objectives**
- Port a two-layer NumPy network (one hidden layer and one output layer, the kind you built
  last semester) to PyTorch tensors.
- Write a softmax cross-entropy loss: the score that says how wrong the network's ten digit
  probabilities are. The direct formula overflows when the raw scores going into it (the
  logits) are very large: it computes a number too big for the computer to store, which
  becomes infinity. Yours must stay correct there.
- Derive the gradients of all four parameters (a weight matrix and a bias vector for each
  layer: `W1`, `b1`, `W2`, `b2`) by hand and check them against autograd
  (PyTorch's automatic differentiation, which records your operations and replays them
  backward).
- Wrap the data in a `Dataset` and the network in an `nn.Module`, then train it with a loop
  you write yourself.
- Explain three design choices in writing.

**Before you start:** follow `SETUP.md` at the top of your repository (one folder above `projects/`; section 6, "Your first submission: week 1", walks you through making the `week01` branch and opening your first pull request, a request on GitHub to merge your `week01` branch into your `main` branch, which is how you hand in each project), and watch this week's three lecture decks (three videos in all).
The two in-class exercises practice the same steps on a smaller model: one layer and two
classes. Tuesday's covers a forward pass, a loss, and gradients by hand checked against
autograd. Parts B–E scale that up to two layers and ten classes. Two things are new there, and
the exercises do not cover them: the softmax loss with its overflow fix (worked by hand at the
top of Part C) and the gradients through the hidden layer (derived in deck 2, with
the formulas in a table in Part D). Thursday's covers the `Dataset`, the `nn.Module`, and the
training loop (Parts F–G).

**What's in the notebook:** Parts A–H build the machine step by step. After Part H, a short
section called "Lucien's shortcut" compares your work with PyTorch's built-in versions. The three
written questions come next. The notebook ends with two optional stretch tasks, which are not
graded, and a look ahead to next week.

**Estimated time:** 5–7 hours of work. Runtime: `bench` under a minute on a laptop CPU;
`manufacture` about 5 minutes on a Colab T4. `bench` is the small run on your laptop's CPU
(10,000 images, 3 epochs; an epoch is one full pass over the training images). `manufacture` is the full run on a T4, one of Google Colab's free
GPUs (all 60,000 images, 10 epochs). The notebook's first cells pick the mode for you: on a
laptop you get `bench`. The graded run is `bench` on your laptop; a `manufacture` run on Colab
is optional this week.

**Check your work:** `uv run pytest projects/week01-entering-the-atelier`

**Submit:** push your `week01` branch, open a pull request into your own `main`, and paste the
pull request link into Canvas by Wednesday at 11:59 pm.

**Grading (100 points)**

| Part | Points |
|---|---|
| Public tests (the checks on your pull request) | 30 |
| Additional grading tests | 30 |
| Code reading: shape comments, docstrings, type hints, a loop you wrote yourself | 25 |
| Written answers | 15 |

The additional grading tests check the same functions as the public tests in harder cases: other
batch sizes and hidden sizes, very large logits (the ten raw scores the network gives each image,
before softmax), a hidden layer whose values before ReLU are exactly 0, and a full `bench`
training run. They also check the rules the notebook states: no autograd inside
`backward`, and `eval()` mode with no gradients inside `evaluate`. You cannot run them, so make
each function correct for any input, not only the ones the public tests use.

"A loop you wrote yourself" means the five steps from Part G, in order (zero the old
gradients, run the model, measure the loss, backpropagate, step the optimizer), with your own
`cross_entropy` as the loss: not `nn.CrossEntropyLoss` or `F.cross_entropy`, and not a library
that writes the loop for you.

**If your run dies:** if training in Part H crashes or will not finish, set
`RESUME_FROM_CHECKPOINT = True` in Part H. That loads a copy of the network we already trained,
so you can still run the rest of the notebook and answer the written questions.
