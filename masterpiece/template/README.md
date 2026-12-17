# Your project's title

Copy this folder into a new **private** repository of your own, add the instructor (GitHub user
HogRed) as a collaborator (repository Settings → Collaborators → Add people), and replace every
line below. Then, in the repository's folder, run `uv init --package --name yourproject` (pick
your own name): it writes a `pyproject.toml` and makes `src/yourproject/`, where your code goes.
Add the packages you use with `uv add` (for example `uv add torch`), and pytest with
`uv add --dev pytest` so `uv run pytest checks` runs your tests. A reader installs everything
with `uv sync`.

This README is your write-up. Keep each section's heading.

## The problem

What the system does, in two or three sentences, with one example input and output.

## The paper

Full reference and link. What the paper does, in your own words.

## The method

How the method works, with its key equations. Say what every symbol means and give each
tensor's shape in the course letters: `B` batch, `T` sequence length (tokens), `C` channels or
features, `H` and `W` image height and width. Name any other letter you use.

## What you built

Which parts you wrote by hand and which you borrowed (a library, a pretrained model). For each
part by hand, the check that shows it is right: a test in `checks/`, a parity check, a small case
you worked by hand.

How to run it, from a fresh clone: the commands, in order, and how long each takes on what
hardware.

## Results

Your numbers on data the model never trained on, next to a baseline (the simplest thing that
could work): for example, a captioner that always writes the most common training caption, or a
VQA model that sees only the question and not the image. Use the paper's own metric where you
can, and say what it measures. Examples of good outputs and bad ones.

## Limits and what you would do next

Where it fails, with examples. What you would try next, and why you expect it to help.

## Acknowledgments

Any generative AI use (which tool, what for), and any code or models you borrowed, with links.

---

Layout: `src/yourproject/` your code · `notebooks/` experiments · `checks/` tests. Make a `data/` folder for
your data and add `data/` to `.gitignore`: datasets stay out of git, and a script in `src/yourproject/` fetches
or builds them.
