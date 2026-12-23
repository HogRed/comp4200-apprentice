Your tests: shape assertions, small cases you can check by hand, and parity checks against a
library. Start by copying the kit's `photo_captioner/test_kit.py` and `tiny_clip_reference.pt`
here. Add your own as `test_something.py` files with `def test_something():` checks (pytest
collects only those names), and run them all with `uv run pytest checks`.

The rubric gives 4 points for checks that can fail: a check passes on correct code and fails on
a broken version. Try it: break one line on purpose, run the check, and watch it fail.
