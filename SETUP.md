# Setting up your bench

Do this once, in the first week. Plan on 30–60 minutes. If you get stuck, bring your
laptop to class on Tuesday; setup problems are the first thing we fix.

## 1. Install the tools

You need **git**, **uv** (it installs Python and every package for you), and a
**GitHub** account.

**Windows (PowerShell):**
```powershell
winget install --id Git.Git -e
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS (Terminal):**
```bash
xcode-select --install          # provides git
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close and reopen your terminal, then check: `git --version` and `uv --version`.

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

## 6. Your first submission: week 0

```bash
git switch -c week00
```

Open `projects/week00-arrival/project.ipynb`, run the first cell, and confirm you see
a line starting `COMP-4200 · week00 · mode: bench`. Complete the notebook, then:

```bash
uv run pytest projects/week00-arrival
git add projects/week00-arrival
git commit -m "Week 0"
git push -u origin week00
```

On GitHub, open a **pull request** from `week00` into `main` **in your own repository**.
A check runs the public tests on your pull request; a green check means they pass.
Paste the pull request's link into the Canvas assignment.

## Every week

```bash
git switch main
git pull upstream main     # get the new project
git push origin main
git switch -c week03       # use the week's number
```

Work in `projects/week03-.../project.ipynb`, run its tests, commit, push, open a pull
request into your own `main`, and submit the link on Canvas. After your project is
graded, merge the pull request.

## Using a Kaggle GPU (manufacture mode)

Later weeks train larger models on Kaggle's free GPUs. In a Kaggle notebook with a GPU
enabled, upload your `project.ipynb` and run this in its first cell:

```python
!pip install -q "git+https://github.com/HogRed/comp4200-apprentice"
```

`workbench.start()` detects the GPU and switches to `manufacture` mode on its own.
