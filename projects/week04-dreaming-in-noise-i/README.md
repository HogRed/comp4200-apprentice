# Week 4 · The Hairspring

*A letter, delivered to the atelier*

> Apprentice,
>
> I coil balance springs by hand, in Le Locle. I have sent you a pin-pricked tracing of my best
> spring, eight thousand pricks. I am told a machine can learn the *shape* of a thing from many
> examples and then make new ones. I do not ask for that yet.
>
> First show me that your machine, shown a tracing that has been shaken for any number of strokes,
> can tell me how it was shaken. If it can do that, I will believe the rest is a matter of patience.
>
> — L. Sandoz, spiraleuse, Le Locle

**Objectives**
- Build two **noise schedules**. A **noise schedule** is the list of numbers `β_1, …, β_T` saying
  how much noise each of the `T` steps adds (`T = 1000` here). You build the linear one from DDPM
  (Denoising Diffusion Probabilistic Models, the 2020 paper by Ho, Jain and Abbeel) and the cosine
  one from Nichol and Dhariwal's 2021 paper. Then compute **ᾱ** ("alpha bar"):
  `ᾱ_t = (1 − β_1)(1 − β_2)…(1 − β_t)`, the share of the original's variance that survives the
  first `t` steps. For the running example `β = [0.1, 0.2, 0.5, 0.5]`, `ᾱ = [0.9, 0.72, 0.36, 0.18]`.
- The **forward process** adds a little Gaussian noise to the data, step after step, until nothing
  of the data is left. It has no learned parts. Write it twice: one step at a time, and as a single
  formula that jumps straight to any step (`x_t = √ᾱ_t·x_0 + √(1 − ᾱ_t)·ε`). Check that the two
  agree.
- Write a sinusoidal **timestep embedding**. It turns the step number `t` (the **timestep**) into a
  vector of sines and cosines a network can read, so the network knows which step it is looking at.
- Build a small **noise predictor**: a multilayer perceptron (MLP, a stack of linear layers with
  nonlinearities between them) that is shown a shaken point and its step number and guesses the
  noise that was added. The notebook shows how its 45,698 parameters add up, layer by layer. This
  guess is what the course calls **noise prediction**.
- Write DDPM's training loss, and the one-jump estimate of the clean point that a noise guess
  gives you.
- Train the noise predictor on Mlle Sandoz's spring, then watch a provided **sampler** (code that
  starts from pure noise and uses your noise guesses to remove it, step by step; you build it next
  week) turn your trained network into new springs. A **generative model** is a model that
  can make new examples that look like its training data; this week you build its first half.
- Explain three results in writing.

**Words you will meet:** **`L_simple`** (the mean squared error between
the network's guess and the true noise), and **`x̂_0`** ("x-zero hat", the clean point a noise guess
implies). The notebook defines each with a worked example before you code it.

**Before you start:** watch this week's three lecture decks (three videos in all). Tuesday's exercise runs the forward process
by hand. Thursday's trains a noise predictor on raw coordinates, first on a ring and then on the
spring, and watches it draw a fuzzy disc; this project gives the coordinates an embedding too. The
notebook's running example (a four-step schedule with `β = [0.1, 0.2, 0.5, 0.5]`) is the one from
the first lecture, so you can check each part on paper first.

**What's in the notebook:** Parts A–F build the pieces, from the schedule to the training loop.
Part G trains your network on the spring and draws what it learned. Lucien's library version and
the written answers come after Part G.

**Data:** none to download. Mlle Sandoz's spring is made by the provided function `hairspring`: it
draws points along a spiral of three turns, adds a little jitter, and rescales, all from a seed you
are given. Do not change it.

**Colab:** run the setup from `student/SETUP.md`, and then add one line after the `--no-deps`
install:

```
!pip install -q diffusers
```

Lucien's way (the last section) uses `diffusers`; the rest of the notebook does not. Keep
`diffusers` out of the cells tagged `export`: the tests load those cells on their own, and your
hand-built functions should not call the library.

**Estimated time:**
- Work: 6–8 hours.
- `bench` (graded): about 1 to 3 minutes for the whole notebook on a laptop CPU (two measured runs).
  Your notebook is not timed: the check on your pull request runs the tests, not the whole
  notebook. Leave the training steps as given anyway, so your numbers can be compared with the
  ones below. Expect an evaluation loss (`L_simple` on a 5,000-point spring held out
  from training) of about 0.25, a `nearest_distance` of about 0.02, and a preview in Part G that
  shows three clean turns.
- `manufacture` (optional this week): 20,000 points and 40,000 training steps. It reached a
  `nearest_distance` of about 0.015. In one measured run its training took about 2 minutes on a
  laptop CPU limited to one thread; your time will vary with the machine. With PyTorch's default
  threading expect it to take longer: the bench notebook ran about 3.5 times slower that way. A small MLP
  gains little from a GPU, so Part G stays on the CPU in both modes.

**What `nearest_distance` means:** the mean distance from each point your preview draws to the
nearest point of a separate reference spring. Two yardsticks help. A fresh set of points from the
real spring scores about 0.0121, so a score near that means your drawings look like real tracings.
Points drawn from a standard Gaussian (pure noise, as at the last step) score about 0.1857.

**Check your work:** `uv run pytest projects/week04-dreaming-in-noise-i`

**Submit:** push your `week04` branch, open a pull request into your own `main`, and paste the
pull request link into Canvas by Wednesday at 11:59 pm.

**Grading (100 points)**

| Part | Points |
|---|---|
| Public tests (the checks on your pull request) | 30 |
| Additional grading tests | 30 |
| Code reading: shape comments, docstrings, type hints, the lecture examples reproduced at the top of each part | 25 |
| Written answers | 15 |

**If your run dies:** set `RESUME_FROM_CHECKPOINT = True` in Part G to load the provided weights.
The run also saves its own weights to your cache folder every few thousand steps.
