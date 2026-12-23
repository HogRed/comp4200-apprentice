Copy one member's finished week 13 notebook here as `project.ipynb` (from
`projects/week13-a-machine-that-obeys/` in their own course repo). Your package may load
`GPTModel`, `load_weights_into_gpt`, `freeze_and_add_lora` and `lora_state_dict` from it. Your
team chooses whose notebook to use. These are your own week 13 work (the weekly starter leaves
the bodies of the last three and `GPTModel.forward` blank; `GPTModel.__init__` is given), so if no one's notebook passes that week's
`test_project.py`, fix one together until it does. That test does not check `lora_state_dict`:
check it yourself, for example that its `"tensors"` hold one `.lora.A` and one `.lora.B` per
wrapped layer and nothing else. Say whose it is in the team README.
