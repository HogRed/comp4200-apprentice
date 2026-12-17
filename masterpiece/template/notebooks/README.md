Notebooks that run your experiments and draw your results. They import your code by its package
name (`from yourproject.model import ...`), which works from inside `notebooks/` because
`uv init --package` installs your project into its own environment. Add `uv add --dev ipykernel`
and choose the project's `.venv` as the notebook's kernel.
