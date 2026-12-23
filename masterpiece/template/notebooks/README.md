Your team's notebooks that run your stages go here: one for stage 1 (the toy captioner with
your GPT, on a laptop CPU) and one for stage 2 (photos on a Colab T4). You write them and choose
their names. They import your package as `from captioner import ...`, which works because
`uv sync` installs it. Choose the project's `.venv` as the kernel on your laptop.

On Colab, make the first cell:

```
from getpass import getpass
import sys
token = getpass("GitHub token: ")
!git clone https://{token}@github.com/<your-team>/<your-repo>.git
%cd <your-repo>
!pip install -e .
sys.path.insert(0, "src")
```

Your team repo is private, so the clone needs a GitHub personal access token in place of a
password (GitHub Docs, "Managing your personal access tokens",
https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens).
`getpass` asks for it each time you run the cell and does not show what you type (Python docs,
https://docs.python.org/3/library/getpass.html), so the token stays out of the cell's code. It can still land in the output: if the clone fails
(a mistyped or expired token), git may print the URL with the token in it. If that happens, clear
the cell's output before you save (on Colab: Edit > Clear all outputs). Then delete that token on
GitHub (Settings > Developer settings > Personal access tokens) and make a new one, because anyone
who saw the output could use the old one. In a
`!` line, IPython fills in `{token}` from the Python variable (IPython docs, "System shell
access", https://ipython.readthedocs.io/en/stable/interactive/reference.html#system-shell-access).
`%cd` moves into the repo and stays there for later cells (a `!cd` would not), so that `.` points
at your project. The last line is needed because Python reads the path file that
`pip install -e .` writes only when it starts: without it, `from captioner import ...` fails
until the session restarts.

Commit notebooks without their outputs. Before you commit, clear them: in JupyterLab choose
Edit > Clear Outputs of All Cells, in VS Code choose Clear All Outputs, and save; or run
`uv run --with nbconvert jupyter nbconvert --clear-output --inplace notebooks/*.ipynb`. A
notebook you edited on Colab goes through that command too before you commit it.
