# The Masterpiece

In Maître Girardet's workshop, an apprentice becomes a master by making one piece alone, start to
finish, and setting it before the Jury (both class meetings of week 15, where each apprentice
demonstrates their Masterpiece live and answers questions about it). This is yours. It is 20% of your course grade.

## What you build

Find a research paper whose method joins **vision and language**, and implement that method
yourself, at a scale that fits your laptop plus a free GPU (Google Colab first, Kaggle as backup).

- **Vision and language, joined.** The project needs an image part and a text part that work
  together: writing a caption for an image, answering a question about an image, generating an
  image from a prompt, or scoring how well an image and a caption match (for example, using an
  image-text model to rank generated captions).
- **Solo.** Every Masterpiece is individual work (see the syllabus, Policies: Academic integrity).
- **A paper's method.** You implement what the paper does, scaled down. Smaller data, a smaller
  model and fewer steps are expected; a different method is not.
- **No proposal and no check-ins.** Choose your paper, build, and come to the Week 14 Thursday
  workshop if you want help in class.

[`PAPERS.md`](PAPERS.md) lists nine papers known to work at this scale. You may pick one of them
or go beyond the list; if you go beyond it, the rubric's first line (a suitable paper) is the one
to check yourself against.

## What "built by hand" means here

The same rule as the weekly projects: you write the core of the method yourself, then check it
against a library version where one exists.

- **By hand:** the part that makes the paper the paper (each paper is described in
  [`PAPERS.md`](PAPERS.md)). For ClipCap, the small network that turns one image embedding into a
  few vectors placed in front of the caption (the "prefix"), and the training that teaches it.
  For FiLM, the layer where the question scales and shifts each image feature channel. For
  classifier-free guidance, the sampling step that mixes the with-caption and without-caption
  predictions, and dropping the caption at random during training (so one model learns both).
- **Library calls are fine for the rest:** data loading, a standard convolution, an optimizer, a
  pretrained image encoder you do not train. Say in your write-up which parts are yours and which
  are borrowed.
- **Your own GPT counts.** The model you finished in P9 and trained in P10 can be the language
  half of your project.

## What is in this kit

| Path | What it is |
|---|---|
| `README.md` | This brief: requirements, due dates, rubric. |
| [`PAPERS.md`](PAPERS.md) | Nine suggested papers, each with what to build and at what scale. |
| [`template/`](template/README.md) | A skeleton to copy into a new private repository. Its README is the outline of your write-up. |
| [`toy_captioner/`](toy_captioner/README.md) | A complete vision + language project at toy size, that trains in under a minute on a laptop. Start from it and replace its parts. |

## Components and due dates

| Component | Due | Share of the Masterpiece | What is graded |
|---|---|---|---|
| The paper | with the write-up | 20% | Choosing a suitable vision + language paper and explaining its method accurately |
| The code | finals week | 40% | The implementation: correctness, the parts built by hand, code quality and comments |
| Demo + write-up | demo in week 15 · write-up in finals week | 40% | The live demo before the Jury, and the final write-up of the whole project |

Exact dates and how to submit are posted on Canvas. If Canvas and this file disagree, Canvas wins.

## Rubric (100 points)

### The paper (20)

| Points | Item | Full marks | Where marks are lost |
|---|---|---|---|
| 8 | **Suitable** | The method joins vision and language, and it can be built at laptop + free-GPU scale. | Only one of vision or language; a method that cannot run at this scale even scaled down. |
| 12 | **Method explained** | The method, accurately, in your own words, with its key equations and what each symbol means. | Paraphrase of the abstract; equations missing or copied without explanation; a step that is wrong. |

### The code (40)

| Points | Item | Full marks | Where marks are lost |
|---|---|---|---|
| 10 | **Runs end to end** | A reader follows your README from a fresh clone to your results. | Missing steps, missing files, hard-coded paths to your laptop. |
| 15 | **Core method by hand** | The heart of the method is your code, checked against a library version where one exists. | The core is a library call; no parity check where one was possible. |
| 10 | **Correctness checks** | Tests in `checks/`: shape assertions, small cases you can check by hand, a parity check. | No checks, or checks that cannot fail. |
| 5 | **Quality and comments** | Week 1's standard: type hints, docstrings, comments that say why and what shape. | Unexplained code, dead code, no shapes. |

### Demo + write-up (40)

| Points | Item | Full marks | Where marks are lost |
|---|---|---|---|
| 15 | **Live demo before the Jury** | Your model runs live, and you can explain what it is doing and answer questions about your code. | A recording in place of a live run; you cannot explain a part of your code. |
| 15 | **Results** | Honest numbers on held-out data, next to a baseline (the simplest thing that could work). | No baseline; numbers on training data only; results that are claimed but not shown. |
| 10 | **Limits and next steps** | Where it fails, with examples, and what you would try next and why. | No failures shown; next steps with no reason. |

## Generative AI

The syllabus's "Generative AI" and "Academic integrity" sections (under Policies) apply to the
Masterpiece in full. Read them before you start; they are the rules, and this kit does not restate
them.

## Getting help

- Office hours and the instructor's meeting calendar are posted on Canvas.
- The Week 14 Thursday class is an ungraded workshop for Masterpiece help.
- Stuck on whether a paper is suitable? Ask before you build, not after.
