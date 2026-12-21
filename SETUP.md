# Setting up your bench

Do this once, in the first week. Plan on 30–60 minutes. If you get stuck, bring your
laptop to class on Tuesday; setup problems are the first thing we fix.

## Before you start: your laptop

The course's PyTorch build runs on:

- **Windows** 10 or 11, 64-bit.
- **macOS 14 (Sonoma) or newer on an Apple Silicon Mac** (M1 or later).
- **Linux**, 64-bit.

An **Intel Mac**, or an Apple Silicon Mac on macOS 13 or older, can't install it. Update
macOS if you can. If you can't, tell your instructor in week 1: you can do every project
on Google Colab in your browser or on a department lab machine.

## 1. Install the tools

You need **git**, **uv** (it installs Python and every package for you), the **GitHub
CLI** (it signs git in to GitHub), and a **GitHub** account.

**Windows (PowerShell):**
```powershell
winget install --id Git.Git -e
winget install --id GitHub.cli -e
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS (Terminal):**
```bash
xcode-select --install          # provides git
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Then install the GitHub CLI: download the macOS installer from <https://cli.github.com>
(or run `brew install gh` if you use Homebrew).

**Linux (Terminal):** install `git` and the GitHub CLI with your distribution's package
manager (see <https://cli.github.com> for `gh`), then install uv:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close and reopen your terminal, then check: `git --version`, `gh --version`, and `uv --version`.

Now sign in and set two git defaults:

```bash
gh auth login                   # choose GitHub.com, HTTPS, and "Login with a web browser"
gh auth setup-git               # lets git push and pull with that sign-in
git config --global pull.rebase false
```

GitHub stopped accepting passwords for git years ago; `gh auth login` is what lets
`git push` work. The last line tells git how to combine work when you pull, so it
doesn't stop and ask.

## 2. Make your private repository

On GitHub, create a **new private repository** named `comp4200-<your-github-username>`.
Leave it **empty**: no README, no .gitignore, no license.

## 3. Clone the course repository and connect yours

Replace `YOU` with your GitHub username:

```bash
git clone https://github.com/HogRed/comp4200-apprentice.git comp4200
cd comp4200
git remote rename origin upstream
git remote add origin https://github.com/YOU/comp4200-YOU.git
git push -u origin main
```

`upstream` is the course repository, where new projects arrive. `origin` is yours,
where your work goes.

## 4. Give your instructor access

In your repository on GitHub: **Settings → Collaborators → Add people → `HogRed`**.
Your instructor needs this to read and grade your pull requests.

## 5. Install the environment

```bash
uv sync
uv run jupyter lab
```

The first `uv sync` downloads Python and PyTorch, which takes a few minutes. JupyterLab
opens in your browser. VS Code with the Jupyter extension also works: pick the
`.venv` interpreter inside `comp4200`.

## 6. Your first submission: week 1

Your first submission is week 1's project. Make its branch:

```bash
git switch -c week01
```

Open `projects/week01-entering-the-atelier/project.ipynb`, run the first two cells (the second one
calls `workbench.start`), and confirm you see a line starting `COMP-4200 · week01 · mode: bench`. Complete the notebook, then:

```bash
uv run pytest projects/week01-entering-the-atelier
git add projects/week01-entering-the-atelier
git commit -m "Week 1"
git push -u origin week01
```

On GitHub, open a **pull request** from `week01` into `main` **in your own repository**.
A check runs the public tests on your pull request; a green check means they pass.
Paste the pull request's link into the Canvas assignment by Wednesday at 11:59 pm.

## Every week

```bash
git switch main
git pull origin main                 # bring in your merged pull requests
git pull --no-edit upstream main     # get the new project
git push origin main
git switch -c week03                 # use the week's number
```

Pull from `origin` first: once you merge a graded pull request on GitHub, your `main`
there has a commit your laptop doesn't, and pushing without it is rejected.

Work in `projects/week03-.../project.ipynb`, run its tests, commit, push, open a pull
request into your own `main`, and submit the link on Canvas. After your project is
graded, merge the pull request.

## Class notebooks

Each class has a notebook on Canvas, with blanks you fill in as we go. Before class, download it
and save it in a folder named `class` inside `comp4200`:

```bash
mkdir class                          # the first time only
```

Open it in JupyterLab or VS Code the same way you open a project, and run the first code cell to
check that it starts. Class notebooks aren't graded.

## Using a GPU on Google Colab (manufacture mode)

Every project runs on your laptop in `bench` mode. A few later weeks also have a
`manufacture` mode that trains a full-size model on a free GPU. Use Google Colab for it.

1. Go to <https://colab.research.google.com> and choose **File → Upload notebook**.
   Upload your `project.ipynb`.
2. Choose **Runtime → Change runtime type → T4 GPU**, then **Save**. Without this step
   you get a CPU, and the notebook stays in `bench` mode.
3. Add a new cell at the very top and run it:

   ```python
   !pip install -q --no-deps "git+https://github.com/HogRed/comp4200-apprentice"

   import os
   from google.colab import drive

   drive.mount("/content/drive")
   os.environ["ATELIER_CACHE"] = "/content/drive/MyDrive/comp4200-cache"
   ```

   `--no-deps` installs only the course's helper code. Colab already has PyTorch and
   Jupyter, and replacing them in a running session can break the notebook. The last two
   lines keep downloaded checkpoints in your Google Drive, so a disconnect doesn't cost
   you the download.
4. Run the notebook. `workbench.start()` detects the GPU and switches to `manufacture`
   mode on its own.
5. When you finish, choose **File → Download → Download .ipynb**, save it over your
   `project.ipynb`, **delete the setup cell you added**, then commit and push as usual.

Colab disconnects after about 90 minutes without activity, and on busy evenings it
sometimes has no free GPU. Start GPU runs early in the week, not the night before.

### If Colab has no GPU: Kaggle

Kaggle gives every account 30 free GPU hours a week. At <https://www.kaggle.com>, choose
**Create → New Notebook**, then **File → Import Notebook** and upload your `project.ipynb`.
Under **Settings → Accelerator**, choose a GPU. Then add this at the top and run it:

```python
!pip install -q --no-deps "git+https://github.com/HogRed/comp4200-apprentice"
```

Kaggle needs phone verification on your account before it turns on GPUs, so do that
once in week 1. Download the notebook when you finish, the same as on Colab.
