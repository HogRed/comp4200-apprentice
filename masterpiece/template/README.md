# Our team's captioner (replace with your project's title)

Team: names and GitHub accounts, and who leads **Lens**, **Join** and **Judge**.

This README is your team's write-up. Replace every paragraph under each heading with your own,
and keep the headings. The steps in "Setting up" are for your first day; delete them once done.

## Setting up (first day; then delete this section)

1. One member makes a new **private** repository on GitHub, copies this folder into it, and adds
   the other members and the instructor (GitHub user HogRed) as collaborators (repository
   Settings → Collaborators → Add people).
2. Copy the kit's given files in, unchanged: `masterpiece/photo_captioner/data.py` and
   `score.py` into `src/captioner/`; `test_kit.py` and `tiny_clip_reference.pt` into `checks/`.
3. Copy your course notebooks into `projects/` (each folder's README says which one), so the
   repo runs from a fresh clone on any computer.
4. Run `uv sync`, then `uv run pytest checks`. All seven checks in `test_kit.py` fail with
   "not built yet": that is the starting line. Each one you turn green is a piece built.

Every change after this goes through a pull request: see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## The problem

What the system does, in two or three sentences, with one photo and the caption it wrote.

## The method, with shapes

How a photo becomes a caption, step by step, with each tensor's shape: the ViT (B, 3, 224, 224)
→ (B, 512); the mapper (B, 512) → (B, K, 768); the prefix and the caption into GPT-2; the
targets with −100; greedy decoding. Use the course letters (`B` batch, `T` tokens, `C`
features, `K` prefix vectors) and name any other letter you use. Cite ClipCap (Mokady et al.
2021) and say where your build differs from it.

## Ours and borrowed

Which parts your team wrote, and who wrote each (name the pull requests). Which parts are given
or borrowed: the kit's `data.py` and `score.py`, OpenAI's weights, GPT-2's weights, the course
notebooks in `projects/`. **Whose code:** say whose week 9, 13 and 14 notebooks are in
`projects/` and why you chose them.

For each part you wrote, the check that shows it is right: a test in `checks/`, a parity
number, a small case worked by hand.

## How to run

From a fresh clone: the commands, in order, and how long each takes on what hardware (laptop
CPU for stage 1, Colab T4 for stage 2).

## Results

Your scores on the 500 test photos, from `results/scores.json` (your code writes it; every number
in it comes from `official_bleu4` and `cider_d` in the kit's `score.py`), next to both baselines:

| | BLEU-4 | CIDEr-D |
|---|---|---|
| Most common training caption | | |
| Nearest neighbour | | |
| Our captioner | | |

Six test photos with their captions, good and bad, each with one of its reference captions.

## Limits and what we would try next

Where it fails, with examples from the six above. What you would try next, and why you expect
it to help.

## Acknowledgments

Any generative AI use (which tool, what for), as in each pull request. Any code or models you
borrowed, with links. COCO's captions: the attribution in `data.py`'s `COCO_ATTRIBUTION`.

---

Layout: `src/captioner/` your package · `checks/` tests · `notebooks/` your stage 1 and stage 2 runs ·
`checkpoints/` the submitted `captioner.pt` · `results/` the submitted captions and scores ·
`projects/` the course notebooks your code loads.
