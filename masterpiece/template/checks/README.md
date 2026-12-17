Your tests: shape assertions, small cases you can check by hand, parity checks against a library.
Add pytest once with `uv add --dev pytest`. Name each file `test_something.py` and each check
`def test_something():`, because pytest only collects those names. Then run `uv run pytest checks`.
For a model of all three kinds, read `masterpiece/toy_captioner/test_toy_captioner.py`.
