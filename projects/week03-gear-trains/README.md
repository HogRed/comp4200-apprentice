# Week 3 · The Survey

*A letter, delivered to the atelier*

> Apprentice,
>
> I survey land for the cantonal registry in Neuchâtel. My assistants have photographed the canton
> from the balloon, square by square, and the crates of tiles now fill my office: fields beside
> forests, rivers beside roads. Each tile must be filed under one of ten uses of the land.
>
> I am told your atelier has ground a lens that sorts M. Vuille's glass plates. Can that lens be
> taught a new trade, or must every apprentice start again from raw brass for every client? I have
> only a thousand tiles labeled, a hundred of each use. Show me which road is shorter, and why.
>
> — J. Perret, géomètre, Neuchâtel

**Objectives**
- Write **batch normalization** (BatchNorm: rescale each channel to mean 0 and variance 1 across
  the batch, then let the network learn its own scale `γ` and shift `β`) yourself. You will write
  the training output; the **running mean and variance**, slow averages BatchNorm keeps across
  training batches; and the evaluation output, where those running averages stand in for the
  batch's own statistics. All three are checked number for number against PyTorch.
- Build a **residual block** (a block that adds its input back onto its output) and stack three of
  them into a ResNet-8 (a **residual network** with 8 layers that hold weights, counted the way
  He et al. count them: one first convolution, two convolutions in each block, and the last
  linear layer) with 78,042 parameters, every BatchNorm in it your own.
- Write per-image **data augmentation** (making new training images by changing old ones slightly,
  so the network sees more variety than the data alone gives): a random crop (pad the image, then
  cut a window at a random offset) and a random left–right flip.
- Train ResNet-8 on Vuille's plates (CIFAR-10) and compare it with last week's `LensNet`.
- Borrow a **pretrained** ResNet-18 (a larger, 18-layer residual network already trained on
  another task) for Perret's tiles,
  train only a new last layer, and compare it with a ResNet-8 trained from scratch.
- Find **where** things are in an image. **Semantic segmentation** gives every pixel a class,
  and **object detection** draws a box round each object, with a class and a score. You will
  write a per-pixel argmax (each pixel takes the class with the highest score), the tightest box
  round a **mask** (a grid of 0s and 1s marking one object's pixels), **IoU** (intersection over
  union: the area two boxes share divided by the area they cover together, from 0 to 1) and
  **non-maximum suppression (NMS)** (keep the highest-scoring box, drop every box whose IoU with
  it is above a threshold, and repeat). You do each one by hand first, then check it against
  torchvision.
- Explain four results in writing.

**Words you will meet:** the **backbone** is the reused part of a pretrained network and the
**head** is the new last layer; a **frozen** layer is one whose weights stay fixed. The notebook's
"Words for this week" defines them, and Part F works them through with numbers: the head's 5,130
parameters, and a frozen BatchNorm whose running mean still moves until you call `.eval()`.

**The story, decoded:** Perret's balloon tiles are EuroSAT satellite images, and his ten uses of
the land are its ten classes. "Teaching the lens a new trade" means **transfer learning**: you
reuse a network trained on one task for another. "Starting again from raw brass" means training a
network from random weights (from scratch). His "thousand tiles, a hundred of each use" is the
small training set in Part F. "Which road is shorter" is the comparison you make in Part F: the
borrowed ResNet-18 against a ResNet-8 trained from scratch on the same 1,000 tiles.

**Before you start:** watch this week's three lecture decks (three videos in all). Tuesday's exercise derives BatchNorm by hand,
and Thursday's builds a plain deep network and a residual one side by side. The notebook's shared
example (four pixels, `x = [1, 1, 3, 3]`) is the one from the first lecture, so you can check each
step on paper first.

**What's in the notebook:** Part A writes BatchNorm (steadying the movement), Part B the residual
shortcut, Part C stacks them into ResNet-8 (the gear train: a chain of blocks that must each pass
the signal on steadily), Part D augmentation, Part E trains ResNet-8 on CIFAR-10, and Part F
borrows ResNet-18 for EuroSAT. Part G (boxes from pixels) builds four small pieces of
segmentation and detection on deck 03's small examples: a per-pixel argmax, a box read off a mask,
IoU, and NMS. Part G is graded like the others, and nothing in it downloads anything. It ends with an **optional, ungraded**
demo that runs a pretrained segmenter and detector on a real photo with your functions; it is
switched off (`RUN_PRETRAINED_DEMO = False`) because it downloads about 90 MB the first time.
Lucien's way, the library calls (`nn.BatchNorm2d` and torchvision's
augmentation) that replace your hand-built pieces, and the written answers come after Part G.

**Data:** CIFAR-10 (Krizhevsky, 2009) and EuroSAT RGB (MIT license), 64×64 satellite tiles in
ten land-use classes: Patrick Helber, Benjamin Bischke, Andreas Dengel and Damian Borth, "EuroSAT:
A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification", *IEEE
Journal of Selected Topics in Applied Earth Observations and Remote Sensing* 12(7):2217–2226, 2019,
<https://doi.org/10.1109/JSTARS.2019.2918242>. The notebook downloads both for you and caches
them. In `bench` mode this project uses 100 EuroSAT tiles per class for training (1,000 in all,
Perret's thousand); `manufacture` uses 500 per class.

**Estimated time:**
- Work: 7–9 hours.
- `bench` (graded) is the small run for your laptop CPU: on the course's build laptop the whole
  notebook took from about 3.3 minutes on a quiet machine to about 6 minutes with other programs
  running (it depends on load; Part G adds well under a second), and about 5 minutes on GitHub's
  test runner (measured once, before Part G; yours will vary). On the build laptop, ResNet-8 then labeled about 60% of the held-back
  CIFAR-10 images correctly (a **validation accuracy** of about 0.60), and the frozen ResNet-18
  about 88% of the held-back EuroSAT tiles.
- `manufacture` is the full-size run for a free Colab GPU (usually a T4), optional this week: roughly
  15 minutes.

**Check your work:** `uv run pytest projects/week03-gear-trains`

**Submit:** push your `week03` branch, open a pull request into your own `main`, and paste the
pull request link into Canvas by Wednesday at 11:59 pm.

**Grading (100 points)**

| Part | Points |
|---|---|
| Public tests (the checks on your pull request) | 30 |
| Additional grading tests | 30 |
| Code reading: shape comments, docstrings, type hints, the lecture example reproduced in Part A | 25 |
| Written answers | 15 |

**If your run dies:** set `RESUME_FROM_CHECKPOINT = True` in Part E. That loads finished
ResNet-8 weights that we provide and skips training, so Part E's minutes column reads `nan`.
