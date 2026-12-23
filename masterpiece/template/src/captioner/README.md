This is your team's `captioner` package. `__init__.py` lists every name the kit's tests and the
grader import. Each is a placeholder for now, except the `CLIP_VIT_B32` config, which is filled
in. Write each part in its own module, then import it in `__init__.py` in place of its
placeholder: for example, write `Mapper` in `mapper.py`, then replace its placeholder with
`from captioner.mapper import Mapper`. Keep every name and signature: the kit's tests and the grader
call many of them by name, with keyword arguments such as `d_in`, `k`, `d_model` and `eot`. Copy `data.py` and `score.py` from the kit's `photo_captioner/` folder into this
folder, unchanged.
