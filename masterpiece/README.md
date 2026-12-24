# The Masterpiece

In Maître Girardet's workshop, an apprentice becomes a master by setting one finished piece before
the Jury. This year the workshop builds one together: an automaton that looks at a photograph it
has never seen and writes what it sees. Your team makes it, and on the Thursday of week 15 it
writes captions live in front of the Jury. It is 20% of your course grade.

## What you build

A program that captions photos, made from parts you built this semester:

- **The lens is yours.** Your week 14 Vision Transformer, built on your week 9 block, gets the
  published weights of OpenAI's CLIP ViT-B/32 image encoder through a loader your team writes, as
  week 11 did for GPT-2. It turns a photo into one vector of 512 numbers.
- **The voice is yours.** GPT-2 124M loaded into your own GPT, as in week 11, with week 13's LoRA
  (rank 16).
- **The join is the paper.** ClipCap (Mokady, Hertz & Bermano 2021): a small network, the
  **mapper**, turns the image vector into K = 10 vectors as wide as GPT-2's word vectors, placed
  in front of the caption as if they were its first words (the **prefix**). Your team builds and
  trains it.

You build it in three stages:

| Stage | What | Where | When |
|---|---|---|---|
| 1 · Shapes | The kit's toy captioner (`toy_captioner/`) with your team's P9 GPT reading a K-vector prefix in place of the toy's language model. The toy's image encoder stays; swapping in your week 14 ViT is optional. | A laptop CPU | Checkpoint, Thursday of week 14 |
| 2 · Photos | CLIP's weights in your ViT; vectors for COCO's 5,000 val2017 photos computed once; the mapper and LoRA trained; BLEU-4 and CIDEr-D on a fixed 500-photo test split, against two baselines. The guide: [`photo_captioner/README.md`](photo_captioner/README.md). | Google Colab's free T4 (Kaggle as backup) | Shown live at the Jury, Thursday of week 15 |
| 3 · Scale-up (optional) | More photos (COCO's train2017), GPT-2 355M, an MLP mapper, beam search. | Jetstream2, or Runpod if Jetstream2 is not approved (capped at $60 a team) | Any time; no grade depends on it |

**The target:** on the 500 test photos, your captioner's CIDEr-D beats the nearest-neighbour
baseline's (a lookup that copies the caption of the most similar training photo).

## Teams and roles

Teams of two or three, assigned in week 10. Each member leads one part and reviews another's
pull requests:

- **Lens:** QuickGELU, the bigger ViT, the weight loader and its parity checks, the photo vectors.
- **Join:** the mapper, the prefix join and its targets, training that resumes after a
  disconnect, the saved checkpoint.
- **Judge:** BLEU-4 by hand, the two baselines, scoring, the six examples, the live demo.

In a team of two, one person leads Lens and Judge. Everyone must understand every part: in finals week each of you has a 10-minute oral alone with
the instructor (it is also your final exam), and there you answer a question on a part you did
not lead.

**Whose code.** The package you write loads your week 9, 13 and 14 code from notebooks you copy
into your team repo (the template gives the folders; it loads nothing itself).
Your team chooses whose: any member's. The names your package uses are your own work in those
weeks (the week 9 and 13 starters and week 14's Tuesday class notebook give their signatures and
leave the bodies blank, apart from a few given constructors such as `LayerNorm.__init__`), so if no one's notebook passes, fix one together
until it does. Say whose you used in your README and in each report.

## What is in this kit

| Path | What it is |
|---|---|
| `README.md` | This brief: the stages, calendar, rubric and rules. |
| [`PAPERS.md`](PAPERS.md) | The paper (ClipCap), the two required readings, and further reading. |
| [`template/`](template/README.md) | Your team repo's starting point: the `captioner` package with a placeholder for every required name, `checks/`, `notebooks/`, `checkpoints/`, `results/`, `projects/`, and the README outline that becomes your write-up. |
| [`toy_captioner/`](toy_captioner/README.md) | Stage 1's start: a whole captioner at toy size that trains in under a minute on a laptop CPU (11 s of training in the course's run, 2026-12-13). |
| [`photo_captioner/`](photo_captioner/README.md) | Stage 2: the guide, the given `data.py` and `score.py`, the fixed split, the parity files and the public checks (`test_kit.py`). |

## Calendar

| When | What |
|---|---|
| Week 10 | Kit released; teams assigned. Read [`PAPERS.md`](PAPERS.md) and start stage 1. |
| Thursday of week 14 | **Checkpoint** in class: stage 1 runs live from a fresh clone. |
| Tuesday of week 15 | Class time for your team's work. |
| Thursday of week 15 | **The Jury:** your team's live demo and questions to the team. Then the peer-evaluation form, in the room. |
| Finals week, the final-exam period | **The oral:** 10 minutes each, alone, three questions on your team's code. It is also your final exam. Sign up on Canvas. |
| Sunday of finals week, 11:59 pm | **Due:** the code and results (your team repo's `main`) and each member's report. |

The exact dates and how to submit are posted on Canvas. If Canvas and this file disagree,
Canvas wins.

## Required interface

The tests import these names from `captioner`, the one package in your repo's `src/`. The
template's `src/captioner/__init__.py` lists each as a placeholder; keep every name and
signature.

- `CLIP_VIT_B32: dict` (the published shape: width 768, 12 heads, 12 blocks, patch 32, image 224,
  output 512) and `build_clip_vit(cfg: dict) -> nn.Module`; `load_clip_visual(model,
  state_dict) -> None`; the model maps (B, 3, 224, 224) to (B, 512).
- `QuickGELU`: CLIP's activation, an `nn.Module`.
- `Mapper(d_in=512, k=10, d_model=768)`: (B, 512) → (B, K, 768).
- `build_inputs_targets(prefix, token_ids, tok_emb, eot=50256, max_tokens=30)`: the prefix and
  the captions' token vectors, and the targets with −100 where the loss skips.
- `Captioner(nn.Module)`, holding the mapper and GPT-2 with LoRA; `save_captioner(model, path)`;
  `load_captioner(path) -> Captioner`.
- `caption(model: Captioner, vectors: Tensor, max_tokens=30) -> list[str]`, greedy, from raw CLIP
  vectors (the captioner normalizes them inside). It returns the decoded tokens as they are
  (spaces at the ends may be stripped); tidy text for display elsewhere.
- `first_batch_ids(cfg, split, captions) -> list[int]`: the photo ids of the first batch your
  training loader draws.
- `bleu4(hypotheses: list[str], references: list[list[str]]) -> float`, corpus-level, 0–100, by
  hand.

The kit's `data.py` and `score.py` go in the same package, unchanged.

## What you submit

Committed to your team repo, with these names:

- `checkpoints/captioner.pt`: the LoRA pairs and the mapper only, 7,410,448 numbers, about 30 MB.
- `results/test_captions.json`: `{image_id: caption}` for the 500 test photos.
- `results/scores.json`: `{"bleu4": .., "cider_d": .., "baseline_common": {"bleu4": ..,
  "cider_d": ..}, "baseline_nn": {"bleu4": .., "cider_d": ..}}`, written with the kit's
  `score.py` (`official_bleu4` and `cider_d`), not your own `bleu4`. The grader rescores your
  captions and both baselines with the same file, and your numbers must match the grader's
  (build the baselines by the rules in the guide's "Two baselines to beat").

Not committed: `clip_vectors.pt` (the template's `.gitignore` lists it). The grader re-embeds a
sample of test photos with your ViT and re-captions with your saved model, and runs hidden tests
on your code.

Each member also submits a **report** on Canvas (see the rubric).

## Rubric (100 points)

60 points are the team's, shared by every member; 40 are yours alone.

| Pts | Part | Full marks |
|---|---|---|
| 5 | Checkpoint (team, week 14 Thu) | 2 runs live from a fresh clone; 2 the team's P9 GPT reads a K-vector prefix; 1 the team's week 14 ViT as the encoder, or the tiny parity test passing |
| 30 | Code (team, finals week) | 8 loader parity ≤ 1e-4, both levels; 6 mapper, prefix join and −100 targets correct; 5 training resumes from a checkpoint; 4 `bleu4` by hand with parity; 4 checks in `checks/` that can fail; 3 week 1's code standard (type hints, docstrings, shapes) |
| 15 | Results (team) | 4 both baselines on the test split; 4 the captioner on the test split, numbers matching the grader's rescore; 4 beats nearest-neighbour CIDEr-D; 3 six examples with failures, and what they would try next |
| 10 | Live demo (team, Jury) | 5 captions three unseen photos live from the saved checkpoint; 3 explains the pipeline with shapes; 2 shows one failure and says why |
| 20 | Questions (individual, finals-week oral) | Three questions, 7 + 7 + 6: one on the part the student led, one on a part they did not, one "change this line: what happens?" |
| 20 | Report (individual, finals week) | About 1,000 words, own words: 6 one mechanism of the system end to end with shapes; 6 what I built and how I checked it; 5 one failure analysed with an example; 3 contribution statement and AI use paragraph |

**Late work** follows the course rule for the code and the report: up to 48 hours late loses 20
of the 100 points; after that it is not accepted. The checkpoint, the Jury and the oral cannot be late.

**The oral is also your final exam.** Your score on it, out of 20, counts here as the questions
line, and the same score counts as the final exam (15% of the course grade): 16 of 20 is 80 on the
final. There is no written final.

At the demo, the instructor brings three photos of his own, not from COCO, and your captioner
writes their captions on a laptop CPU from your saved checkpoint.

## Peer evaluation

At the end of the Jury, each of you fills in one short form. For each teammate: did they do their share,
some of it, or little of it, and one sentence on what they did. It is information for the
instructor, not a formula. It feeds only your report's score: a member whom both the forms and
their own report show did little may get a lower report score. It never changes your oral score
(your final exam) or the team's 60.

## Working as a team, honestly

The syllabus's **Academic integrity** policy (in the syllabus on Canvas, under Policies) applies
in full. So does its **Generative AI** policy, except for the one change for the Masterpiece
below. Four team rules on top:

1. One **private** repo per team, with HogRed (the instructor) as a collaborator.
2. Every member commits under their own GitHub account, through **pull requests reviewed by
   another member** (the template's `CONTRIBUTING.md`).
3. Code is never shared between teams. Talking about ideas is fine.
4. AI use is acknowledged in each pull request and in your README's Acknowledgments.

Your report's contribution statement names the pull requests you wrote and the ones you reviewed.
The instructor reads `git log` beside it.

### Using AI on the Masterpiece

On this project, and only this one, you may use a generative AI tool to write code, as well as to
explain it and debug it. This semester you built the GPT and the ViT by hand. Here the test is
whether your team can load real weights into them, join them into a working captioner and
understand all of it.
Three conditions:

1. **You can explain every line your team submits.** At the finals-week oral each of you answers three
   questions alone, with no notes, no AI and no teammates, and one is on a part you did not lead.
   "The AI wrote that part" earns no marks. Reasoning it out from the code on the screen earns
   full marks.
2. **The build rules still hold.** The lens is your own ViT with your own loader: no `clip`,
   `open_clip`, `timm` or `transformers` import anywhere in your repo. The grader's tests check
   your package in `src/` and every notebook, and the instructor reads the rest. Code an AI tool
   wrote counts as your team's, so if it imports `open_clip`, your team did.
3. **Say what you used.** Each pull request names the tool and what it did, and your README's
   Acknowledgments sum it up (rule 4 above). Your report has a short AI use paragraph: which tools, what for, and one place where you checked or
   corrected what a tool gave you. If you used none, say so.

Your report is your own writing: this exception covers code, not the report, so the syllabus
policy holds for it in full.

## Six sample questions

At the oral each of you gets three questions like these, about your own team's code. Practise
answering them out loud, with shapes.

1. Your loader splits `in_proj_weight` into three. What shape is each piece, and which comes
   first?
2. A build with tanh GELU in place of QuickGELU gives outputs with cosine 0.97 to OpenAI's. Why
   does your parity check fail it anyway?
3. Why does the last prefix slot, not the first caption token, predict the first word?
4. Change `k=10` to `k=5` in your `Mapper`. Which shapes change, and how many numbers does the
   mapper have now?
5. Your BLEU is 0 on one caption. Why is the corpus score not 0?
6. Why does "on the" add nothing to a caption's CIDEr-D?

## Getting help

- Office hours and the instructor's meeting calendar are posted on Canvas.
- The Thursday of week 14 (after the checkpoints) and the Tuesday of week 15 are class time for
  the Masterpiece.
- Stuck on a part for more than a day? Ask early: a short question in week 14 saves a long night
  in finals week.
