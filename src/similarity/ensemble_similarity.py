"""Approach 5: Ensemble semantic similarity — combining approaches for better discrimination.

Combines existing approaches (BERT, TF-IDF, FastText) using different strategies
to explore how intelligent combination affects the HIGH/LOW discrimination gap.

Variants:
  5a: Weighted average (0.6*BERT_2d + 0.4*TF-IDF_4c)
  5b: BERT consensus (0.55*BERT_2d + 0.45*BERT_2b)
  5c: Triple (0.50*BERT_2d + 0.35*TF-IDF_4c + 0.15*FastText_1c)
  5d: Gated — BERT_2d * (TF-IDF_4c ^ 0.3)
  5e: Min-veto — min(BERT_2d, TF-IDF_4c)
  5f: Geometric mean — BERT_2d^0.65 * TF-IDF_4c^0.35
"""

from .base import clamp_score
from .bert_similarity import bert_minilm_normalized, bert_mpnet_raw
from .tfidf_similarity import tfidf_weighted
from .fasttext_similarity import fasttext_lemmatized


def ensemble_weighted_avg(text_a: str, text_b: str) -> float:
    """5a: Weighted average — 0.6*BERT_2d + 0.4*TF-IDF_4c.

    Weight rationale: For LOW < 0.50, we need w_bert < 0.636
    (from: 0.545*w + 0.421*(1-w) < 0.50 => w < 0.636).
    We use 0.60 for a safety margin.
    """
    score_2d = bert_minilm_normalized(text_a, text_b)
    score_4c = tfidf_weighted(text_a, text_b)
    return clamp_score(0.6 * score_2d + 0.4 * score_4c)


def ensemble_bert_consensus(text_a: str, text_b: str) -> float:
    """5b: BERT consensus — 0.55*BERT_2d + 0.45*BERT_2b.

    Same-family averaging. Proves it can't fix a shared blind spot:
    both 2d (LOW=0.545) and 2b (LOW=0.569) have LOW>0.50, so no
    weighted average of them can push LOW below 0.50.
    """
    score_2d = bert_minilm_normalized(text_a, text_b)
    score_2b = bert_mpnet_raw(text_a, text_b)
    return clamp_score(0.55 * score_2d + 0.45 * score_2b)


def ensemble_triple(text_a: str, text_b: str) -> float:
    """5c: Triple — 0.50*BERT_2d + 0.35*TF-IDF_4c + 0.15*FastText_1c.

    Pedagogical counterexample: adding FastText_1c (GAP ~0) dilutes
    discrimination. The GAP drops from 0.340 (2d alone) to ~0.289.
    """
    score_2d = bert_minilm_normalized(text_a, text_b)
    score_4c = tfidf_weighted(text_a, text_b)
    score_1c = fasttext_lemmatized(text_a, text_b)
    return clamp_score(0.50 * score_2d + 0.35 * score_4c + 0.15 * score_1c)


def ensemble_gated(text_a: str, text_b: str) -> float:
    """5d: Gated — BERT_2d * (TF-IDF_4c ^ 0.3).

    Multiplicative gate: when entities differ, TF-IDF fires low and
    suppresses the overall score. alpha=0.3 balances preservation of
    HIGH scores with suppression of LOW scores. Expected best GAP.
    """
    score_2d = bert_minilm_normalized(text_a, text_b)
    score_4c = tfidf_weighted(text_a, text_b)
    if score_4c <= 0:
        return 0.0
    return clamp_score(score_2d * (score_4c ** 0.3))


def ensemble_min_veto(text_a: str, text_b: str) -> float:
    """5e: Min-veto — min(BERT_2d, TF-IDF_4c).

    Most conservative: any approach can veto. Guarantees
    LOW = min(component LOWs), giving the lowest possible LOW.
    """
    score_2d = bert_minilm_normalized(text_a, text_b)
    score_4c = tfidf_weighted(text_a, text_b)
    return clamp_score(min(score_2d, score_4c))


def ensemble_geo_mean(text_a: str, text_b: str) -> float:
    """5f: Geometric mean — BERT_2d^0.65 * TF-IDF_4c^0.35.

    Naturally penalizes when either component is low (unlike arithmetic
    mean). Best overall trade-off: highest HIGH among approaches that
    achieve LOW < 0.50.
    """
    score_2d = bert_minilm_normalized(text_a, text_b)
    score_4c = tfidf_weighted(text_a, text_b)
    if score_2d <= 0 or score_4c <= 0:
        return 0.0
    return clamp_score((score_2d ** 0.65) * (score_4c ** 0.35))
