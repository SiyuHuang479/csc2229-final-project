"""
Shared text-reconstruction metrics for Phase 4.

The main empirical privacy metrics are:
- token precision
- token recall
- token F1
- sentence BLEU
- normalized exact match

Token metrics use simple lowercase word-token normalization so clean and noisy
Vec2Text outputs are evaluated consistently.
"""

from __future__ import annotations

import re
from collections import Counter

import sacrebleu


TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def normalize_tokens(text: str) -> list[str]:
    """Lowercase and keep Unicode word tokens."""
    return TOKEN_PATTERN.findall(text.lower())


def token_precision_recall_f1(
    reference: str,
    prediction: str,
) -> tuple[float, float, float]:
    """
    Bag-of-token precision, recall, and F1.

    Duplicate tokens are counted via Counter intersection.
    """

    ref_tokens = normalize_tokens(reference)
    pred_tokens = normalize_tokens(prediction)

    if not ref_tokens and not pred_tokens:
        return 1.0, 1.0, 1.0

    if not ref_tokens or not pred_tokens:
        return 0.0, 0.0, 0.0

    overlap = sum(
        (Counter(ref_tokens) & Counter(pred_tokens)).values()
    )

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    return float(precision), float(recall), float(f1)


def sentence_bleu(
    reference: str,
    prediction: str,
) -> float:
    """
    Sentence BLEU on a 0-1 scale.

    SacreBLEU returns 0-100, so divide by 100.
    """
    if not prediction.strip():
        return 0.0

    return float(
        sacrebleu.sentence_bleu(
            prediction,
            [reference],
            smooth_method="exp",
        ).score
        / 100.0
    )


def normalized_exact_match(
    reference: str,
    prediction: str,
) -> float:
    """Exact match after lowercase word-token normalization."""
    ref = " ".join(normalize_tokens(reference))
    pred = " ".join(normalize_tokens(prediction))
    return float(ref == pred)
