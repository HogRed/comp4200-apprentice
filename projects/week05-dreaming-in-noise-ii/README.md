# Week 5 · The Blotted Ledger

*A letter, delivered to the atelier* · **★ Proof I**

> Apprentice,
>
> The damp has reached my cellar. The old ledgers on the lowest shelf are blotted: in many
> figures the lower half has run into a brown stain, and my clerks argue over whether a mark was
> a 7 or a 9. I ask two things of your machine.
>
> First, show me that it can *write* a figure the way my clerks wrote them, with no figure in
> front of it to copy.
>
> Second, give it a figure whose lower half is lost, and have it restore that half **without
> touching the half I can still read**.
>
> — É. Huguenin, at the case depot

**Proof I.** This is the first of the course's milestone projects. It is graded like any other
week (see the table below), with the same points and the same split. What makes it a milestone is
that it brings together everything from weeks 1 to 5: your own model, trained from scratch,
writing and restoring digits.

**Objectives**
- Write one step of the **reverse process**. The reverse process runs the forward process
  backwards: it starts from pure noise and takes one small step at a time toward an image. Each
  step draws `x_{t−1}` from the **posterior**, the distribution of the slightly less noisy image
  `x_{t−1}` given the noisy image `x_t` and the clean image `x_0`. Its variance is written `β̃_t`.
  While sampling you do not know `x_0`, so you use the network's best guess `x̂_0` (the clean
  image its noise guess implies), clamped to `[−1, 1]`, the range real pixels live in.
- Chain 1,000 of those steps into **ancestral sampling** (**ancestral sampling** draws each
  `x_{t−1}` from a Gaussian whose mean the network sets and whose spread the schedule sets), and
  turn pure noise into a digit.
- Build a small **U-Net** with 147,681 parameters (a **U-Net** is a convolutional network that
  shrinks the image to see all of it, then grows it back to full size). It uses a **transposed
  convolution** to grow a feature map (each input value paints a small tile of the output), a
  **skip connection** to hand each level's detail across to the matching level on the way up, and
  **GroupNorm** (**GroupNorm** normalizes each image on its own, over groups of channels, instead
  of over the batch as BatchNorm does).
- Train it on MNIST digits with last week's loss, and judge what it draws with a provided digit
  classifier.
- Meet **DDIM** (denoising diffusion implicit models: a sampler that skips most of the 1,000
  steps by taking larger steps that add no fresh noise, using the same trained network) and
  `diffusers` (Hugging Face's diffusion library), which is Lucien's way.
- Write **inpainting** (**inpainting** fills in a missing part of an image) with RePaint. At every
  step, take the half you can read, add forward-process noise to bring it to the same step `t − 1`
  as the model's sample, and paste it in wherever `keep = 1`. The model draws only the pixels
  where `keep = 0`.
  Then see Stable Diffusion do the production version, in a **latent** space (a **latent** is a
  small grid of numbers an autoencoder squeezes a picture into).
- Explain three results in writing.

**Words you will meet:** `clip_x0`, the switch that clamps `x̂_0` to `[−1, 1]`; `keep`, the mask
that is 1 where a pixel is known and 0 where it is lost; and **RePaint**, the name of the
inpainting method. The notebook defines each with a worked example before you code it.

**Before you start:** watch this week's three lecture decks (three videos in all). Tuesday's exercise runs a reverse step and a
transposed convolution by hand, and Thursday's builds the U-Net's pieces and trains it on digits.
The notebook's running example is week 4's four-step schedule, `β = [0.1, 0.2, 0.5, 0.5]`, the one
from the lectures, so you can check each part on paper first. As last week, papers count steps
`t = 1, …, T` and code indexes `betas[t]` with `t = 0, …, T − 1`: **the paper's `t` is the code's
`t + 1`**.

**What's in the notebook:** Parts A–F build the pieces: one step back, the whole sampler, the
U-Net, training, new digits, and inpainting. Lucien's way appears in three places: the `diffusers`
schedulers in Part E, the library U-Net in Part C, and Stable Diffusion in Part F. The written
answers come last.

**Data:** MNIST, through `datasets.mnist` as in week 1; nothing to download by hand. Part E's digit
classifier ("the loupe") and Part F's blotted digits come with the notebook. Do not change the
provided cells.

**Colab (the `manufacture` run):** run the setup from `student/SETUP.md`, and then add the
`diffusers` line after the `--no-deps` install:

```
!pip install -q diffusers
```

Choose a **T4 GPU** runtime. The notebook switches to `manufacture` mode on its own when it finds
the GPU; to force it, set `os.environ["ATELIER_MODE"] = "manufacture"` before `workbench.start()`.
In `manufacture`, training saves `week05-unet.pt` to your cache folder after every epoch, so you
can inspect it. If the run dies, see **If your run dies** below.

The Stable Diffusion cell is Colab-only and runs only in `manufacture`. It needs `transformers`,
and `accelerate` is recommended (without it the weights still load, more slowly and with more
memory):

```
!pip install -q transformers accelerate
```

It downloads about 5 GB of weights (measured on a laptop) and uses the model
`stable-diffusion-v1-5/stable-diffusion-inpainting`, which is released under the CreativeML
OpenRAIL-M licence; read it before you use the weights for anything beyond this course. The cell
runs 25 denoising steps on a watch dial and prints its own time.

Skip this cell on a laptop. In `bench` mode it only prints a note. Do not force `manufacture` on a
CPU: that trains on 60,000 digits for 20 epochs and takes hours.

Keep `diffusers` out of every cell tagged `export`. The tests load those cells on their own, and
your hand-built functions must not call the library.

**Estimated time:**
- Work: 8–10 hours.
- `bench` (graded): 10,000 training digits at 16×16 pixels and 8 epochs of training. The whole
  notebook took about 1.4 to 1.7 minutes on the development laptop's CPU (plugged in, otherwise
  quiet; the time moves from run to run). A slower or busier machine, or the test runner, takes
  longer, and the graded run has a 10-minute budget.
  The network reaches a validation loss of about 0.045 (a network that always guessed zero noise
  would score about 1), and the digit classifier reads about 92% of real validation digits
  correctly. At this size the digits are rough: expect about a quarter of the 16 ancestral samples
  to be read with confidence (more than 90% sure), with many of the rest grey blobs, and
  the notebook prints how many of the 8 restored digits the classifier reads correctly, next to
  the same count for the blotted digits. Your numbers will differ a little with hardware.
- `manufacture` (optional this week): 60,000 digits at 28×28 and 20 epochs, with a larger U-Net
  (542,529 parameters), and the Stable Diffusion cell. Digits
  should come out much cleaner here.

**Check your work:** `uv run pytest projects/week05-dreaming-in-noise-ii`

**Submit:** push your `week05` branch, open a pull request into your own `main`, and paste the
pull request link into Canvas by Wednesday at 11:59 pm.

**Grading (100 points)**

| Part | Points |
|---|---|
| Public tests (the checks on your pull request) | 30 |
| Additional grading tests | 30 |
| Code reading: shape comments, docstrings, type hints, the lecture examples reproduced at the top of each part | 25 |
| Written answers | 15 |

**If your run dies:** set `RESUME_FROM_CHECKPOINT = True` in Part D. That downloads the course's
provided `manufacture` model (28×28) from the course repository's releases, not your partial run.
Until the course has posted that model, the cell stops with an `Unknown checkpoint` error. The
download is saved under the same name, `week05-unet.pt`, so it replaces your own file in
the cache folder. Copy your file elsewhere first if you want to keep it. The notebook then resizes
the training and validation digits to 28×28 to match and goes on with sampling and inpainting.
