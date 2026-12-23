The submitted results go here:

- `test_captions.json`: `{image_id: caption}` for the 500 test photos.
- `scores.json`: `{"bleu4": .., "cider_d": .., "baseline_common": {"bleu4": .., "cider_d": ..},
  "baseline_nn": {"bleu4": .., "cider_d": ..}}`: your captioner's and the two baselines' (the most
  common training caption, and the nearest-neighbour lookup; see the photo_captioner guide, "Two
  baselines to beat") BLEU-4 and CIDEr-D. Every number comes from `official_bleu4` and `cider_d`
  in the kit's `photo_captioner/score.py`. Do not use the `bleu4` your team writes by hand (the
  Judge's): it is for the parity check, and it can differ slightly from nltk's. The grader
  rescores `test_captions.json` with the same `score.py`, and the numbers in `scores.json` must
  match the grader's.
