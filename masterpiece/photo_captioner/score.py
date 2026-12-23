"""Given code for stage 2: the scores the grader uses, CIDEr-D and the official BLEU-4.

This file is the same in the kit and in the reference. You do not type it; you use it, and
your own `bleu4` is checked against `official_bleu4` (the stage 2 guide,
`photo_captioner/README.md`, works both scores by hand). It imports nothing from your package.

- `tokenize(text)`: lower case, words `[a-z0-9']+`, the same tokens for every score.
- `cider_d(hypotheses, references)`: CIDEr-D (Vedantam et al. 2015, §8), reported ×100 as
  papers report it, like BLEU (ClipCap's 113.08 is the COCO toolkit's 1.1308).
- `cider_d_ngram(hypothesis, references, all_references, n)`: one n-gram length's part of the
  score for one photo, ×10; the guide's bigram hand example is this with n = 2 (9.56).
- `official_bleu4(hypotheses, references)`: corpus BLEU-4, 0–100, from `nltk`.

Not the COCO toolkit's tokenizer, so numbers sit near published ones, not on them.
"""

from __future__ import annotations

import math
import re
from collections import Counter

WORD = re.compile(r"[a-z0-9']+")
MAX_N = 4  # n-grams of 1 to 4 words
SIGMA = 6.0  # the length penalty's width, fixed by the CIDEr-D authors


def tokenize(text: str) -> list[str]:
    """Lower-case a caption and keep its words.

    Args:
        text: A caption.

    Returns:
        Its words: "A dog's ball." -> ["a", "dog's", "ball"]. No stemming (CIDEr-D's rule).
    """
    return WORD.findall(text.lower())


def _grams(words: list[str], n: int) -> Counter:
    """Count each run of n words: {(w1, ..., wn): count}."""
    return Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def document_frequency(all_references: list[list[str]]) -> list[Counter]:
    """For each n-gram, how many photos have it in at least one of their references.

    Args:
        all_references: For every photo in the test set, its reference captions.

    Returns:
        A list of MAX_N Counters; entry n − 1 maps each n-gram to its photo count.
    """
    df = [Counter() for _ in range(MAX_N)]
    for refs in all_references:
        words = [tokenize(r) for r in refs]
        for n in range(1, MAX_N + 1):
            df[n - 1].update(set().union(*(_grams(w, n) for w in words)))  # once per photo
    return df


def _weights(words: list[str], n: int, df: Counter, photos: int) -> dict[tuple, float]:
    """A caption's n-gram vector: count × log(photos / photos holding the n-gram).

    An n-gram no reference holds gets log(photos / 1), as the COCO toolkit does (max(1, df)),
    so the log never divides by zero.
    """
    return {
        g: count * (math.log(photos) - math.log(max(1, df[g])))
        for g, count in _grams(words, n).items()
    }


def _norm(vector: dict[tuple, float]) -> float:
    """The vector's length: the square root of the sum of its squares."""
    return math.sqrt(sum(x * x for x in vector.values()))


def _ngram_score(
    hypothesis: list[str], references: list[list[str]], n: int, df: Counter, photos: int
) -> float:
    """One photo's CIDEr-D for one n: the mean over its references, ×10."""
    hyp = _weights(hypothesis, n, df, photos)
    hyp_norm = _norm(hyp)
    total = 0.0
    for ref_words in references:
        ref = _weights(ref_words, n, df, photos)
        ref_norm = _norm(ref)
        if hyp_norm == 0 or ref_norm == 0:
            continue  # no n-grams, or only n-grams every photo has: nothing to compare
        # The caption's weight is capped at the reference's (the same weight multiplies both
        # counts, so this caps the count): repeating a word earns nothing extra.
        dot = sum(min(w, ref.get(g, 0.0)) * ref.get(g, 0.0) for g, w in hyp.items())
        penalty = math.exp(-((len(hypothesis) - len(ref_words)) ** 2) / (2 * SIGMA**2))
        total += dot / (hyp_norm * ref_norm) * penalty
    return 10 * total / len(references)


def cider_d_ngram(
    hypothesis: str, references: list[str], all_references: list[list[str]], n: int
) -> float:
    """One photo's CIDEr-D part for n-grams of one length.

    Args:
        hypothesis: The caption written for the photo.
        references: That photo's reference captions.
        all_references: Every test photo's references (the rarity weights come from these).
        n: The n-gram length.

    Returns:
        10 × the mean, over the references, of (capped caption · reference) /
        (‖caption‖ · ‖reference‖) × e^(−(c − r)² / (2 · 6²)), c and r the two word counts. Only
        the dot product uses the capped caption vector; its length is the uncapped one's, as in
        the paper and pycocoevalcap. The guide's hand example:
        "cat is on the mat" against "the cat is on the mat", bigrams, three photos: 9.56.
    """
    df = document_frequency(all_references)[n - 1]
    refs = [tokenize(r) for r in references]
    return _ngram_score(tokenize(hypothesis), refs, n, df, len(all_references))


def cider_d(hypotheses: list[str], references: list[list[str]]) -> float:
    """CIDEr-D over a test set (Vedantam et al. 2015, §8, eq. 4–5).

    Args:
        hypotheses: One caption per photo.
        references: For each photo, its reference captions.

    Returns:
        100 × the mean over photos of the mean over n = 1..4 of `cider_d_ngram`. The ×10 inside
        `cider_d_ngram` is the paper's; the ×100 is the percent papers report (the COCO
        toolkit returns the score without it). Rarity weights come from these references, so
        the same captions score the same only on the same test set.

    Raises:
        ValueError: if the lists differ in length or are empty.
    """
    if len(hypotheses) != len(references) or not references:
        raise ValueError(f"{len(hypotheses)} hypotheses but {len(references)} reference sets")
    df = document_frequency(references)
    photos = len(references)
    total = 0.0
    for hypothesis, refs in zip(hypotheses, references):
        hyp, ref_words = tokenize(hypothesis), [tokenize(r) for r in refs]
        total += (
            sum(_ngram_score(hyp, ref_words, n, df[n - 1], photos) for n in range(1, MAX_N + 1))
            / MAX_N
        )
    return 100 * total / photos  # reported as a percent, like BLEU


def official_bleu4(hypotheses: list[str], references: list[list[str]]) -> float:
    """Corpus BLEU-4, 0–100, the grader's: `nltk`'s `corpus_bleu` on `tokenize`'s words.

    Args:
        hypotheses: One caption per photo.
        references: For each photo, its reference captions.

    Returns:
        100 × nltk's corpus BLEU with weights (¼, ¼, ¼, ¼) and no smoothing; 0.0 when a
        precision is 0 (nltk itself returns about 7e-78 there, about 7e-76 once ×100, so
        anything under 1e-9 is written as 0.0).
    """
    import warnings

    from nltk.translate.bleu_score import corpus_bleu

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # nltk warns when an n-gram precision is 0
        score = 100 * corpus_bleu(
            [[tokenize(r) for r in refs] for refs in references],
            [tokenize(h) for h in hypotheses],
        )
    return 0.0 if score < 1e-9 else score
