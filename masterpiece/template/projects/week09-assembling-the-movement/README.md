Copy one member's finished week 9 notebook here as `project.ipynb` (from
`projects/week09-assembling-the-movement/` in their own course repo). Your package may load the
week 9 project's (P9's) `TransformerBlock` from it, with the cells it needs (`MultiHeadAttention`
and the `causal_mask`, `masked_softmax` and `dropout` it calls, `LayerNorm`, `FeedForward` and
`GELU`), plus the notebook's import cell (`math`, `torch`, `nn`). The template does not load it for
you: call the atelier package's `atelier.nbimport.load_exports` (installed with the template's
dependencies), which runs every cell tagged `export`. Your team chooses whose notebook to use. These are your
own work (the week 9 starter leaves their bodies blank, apart from the given
`MultiHeadAttention.__init__` and `LayerNorm.__init__`; the attention pieces you wrote in week 8
and pasted in), so if no one's notebook passes that
week's `test_project.py`, fix one together until it does. Say whose it is in the team README.
