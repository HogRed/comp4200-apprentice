# Week 2 · The Lens Grinder

*A letter, delivered to the atelier*

> Apprentice,
>
> I make daguerreotypes, and I have made a great many. Thousands of small glass plates now sit
> in my cabinets, unsorted: horses beside ships, cats beside carriages. I want a machine that
> sorts them into ten kinds.
>
> I am told the apprentices of Maître Girardet's atelier grind their own lenses. I know lenses.
> A lens I cannot inspect I do not trust, so I will take only one whose every surface has been
> checked against a master. Grind it, check it, and then show me what it sees.
>
> — M. A. Vuille, daguerreotypist, La Chaux-de-Fonds

**Objectives**
- Count how many places a small window fits on an image, and write the count as a formula.
- Build a convolution two ways: with explicit loops, and as one matrix multiply over patches
  (a **patch** is the block of pixels inside one window). The second way is called **im2col**,
  "image to columns": every patch is flattened into one line of a matrix, the **patch
  matrix**. The name says columns because some libraries stack the patches as columns. Ours
  stacks them as rows, and the arithmetic is the same.
- Derive the three gradients of a convolution by hand: with respect to the bias, the kernel
  weights, and the input. The input gradient is the new one. Each window sends its gradient
  back to the pixels it covered, and where windows overlap the contributions are added (this
  step is called **col2im**, "columns to image"). Check all three against autograd, PyTorch's
  automatic gradients.
- Plug your forward and backward into PyTorch with `torch.autograd.Function` (PyTorch's way to
  let you supply both the forward step and its gradient yourself), wrap them in your own
  `Conv2d` layer, and train a network whose convolutions run on your code. The pictures are
  CIFAR-10: 60,000 small color photographs in ten classes (airplane, automobile, bird, cat,
  deer, dog, frog, horse, ship, truck). 50,000 are for training, and 10,000 are held back to
  test the network on pictures it has never seen. M. Vuille's "carriages" are its automobiles
  and trucks.
- Explain three design choices in writing.

**Words you will meet:** a **convolution** slides a small grid of weights, the **kernel**,
across an image. At each position (each **window**) it multiplies the pixels under the kernel by
the kernel's weights, adds them up, and then adds one more learned number, the **bias**. That
total is one pixel of the output. The **stride** is how far the window moves between positions,
and the **padding** is a border of zeros added around the image so the window can sit over the
edges. Part A defines stride and padding with a worked example.

**The story, decoded:** the "master" in the letter is PyTorch's own convolution. In Parts A–C
your output size and both of your convolutions are checked against the function `F.conv2d`. In
Part E your three gradients from Part D are checked against the gradients autograd computes
through `F.conv2d`. In Part F your `Conv2d` layer is checked against PyTorch's layer,
`nn.Conv2d`, which calls `F.conv2d` inside.

**Before you start:** watch this week's three lecture decks (three videos in all). Tuesday's exercise
builds a single-channel convolution with loops, and Thursday's compares a dense network with a
small convolutional one on CIFAR-10. This project is where you build the full convolution
yourself. The notebook's shared example (a 3×3 image and a 2×2 kernel) is the one from the
lectures, so you can check each step on paper first.

**What's in the notebook:** Parts A–H build the lens step by step. Lucien's shortcut (the
one-line library call, `nn.Conv2d`, that replaces your hand-built layer) and the written answers
come after Part H.

**Estimated time:** 5–7 hours of work.

**Runtime:** the notebook runs at two sizes.
- `bench` is the small run for your laptop. It trains on 20,000 of the 50,000 training images:
  about 2 to 5.5 minutes of training on a laptop CPU, and 3 to 7 minutes for the whole
  notebook. Allow longer if your laptop is busy with other programs or running on battery. It
  then checks itself on 2,000 of the held-back images. Expect it to label about 67% of them
  correctly (a **validation accuracy** of about 0.67).
- `manufacture` is the full-size run, meant for Colab's free GPU (a T4). It trains on all 50,000
  training images, checks itself on all 10,000 held-back ones, and reaches a validation
  accuracy of about 0.73. On a laptop CPU the training takes about 11 to 17 minutes (13 to 20
  for the whole notebook); allow longer if your laptop is busy.

The graded run is `bench` on your laptop. A `manufacture` run on Colab is optional this week.

**Check your work:** `uv run pytest projects/week02-grinding-the-lens`

**Submit:** push your `week02` branch, open a pull request into your own `main`, and paste the
pull request link into Canvas by Wednesday at 11:59 pm.

**Grading (100 points)**

| Part | Points |
|---|---|
| Public tests (the checks on your pull request) | 30 |
| Additional grading tests | 30 |
| Code reading: shape comments, docstrings, type hints, the worked example reproduced in your notebook (see below) | 25 |
| Written answers | 15 |

**The worked example, reproduced:** each Part starts with a "By hand" step on the shared 3×3
image and 2×2 kernel. Work it on paper first. Then run the check cells: they call your own
functions on the same example and print five things (the patch matrix, the output `Y`, and the
three gradients). Each one that matches the hand answer is worth 1 point.

**If your run dies:** set `RESUME_FROM_CHECKPOINT = True` in Part H to load the provided weights.
