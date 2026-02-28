"""Approach 3: Hybrid BERT + BM25 similarity with stepwise ablation.

BM25 computed symmetrically (both directions averaged), normalized via tanh.
Uses BI corpus as background for meaningful IDF values.

Variants:
  3a: BM25 only (raw tokens)
  3b: BM25 + stop word removal
  3c: Hybrid 0.7*BERT + 0.3*BM25 (raw)
  3d: Hybrid 0.7*BERT + 0.3*BM25 (stop words removed)
"""

import json
import math
import os

from rank_bm25 import BM25Okapi

from .base import clamp_score

_minilm_model = None
_corpus_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "bi_corpus.json")


def _get_minilm():
    global _minilm_model
    if _minilm_model is None:
        from sentence_transformers import SentenceTransformer
        _minilm_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _minilm_model


def _get_stop_words() -> frozenset:
    from .preprocessing import ENGLISH_STOP_WORDS
    return ENGLISH_STOP_WORDS


def _load_corpus_tokens(tokenize_fn) -> list[list[str]]:
    with open(_corpus_path, "r") as f:
        corpus = json.load(f)
    return [tokenize_fn(doc) for doc in corpus]


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _remove_stopwords(tokens: list[str]) -> list[str]:
    stop_words = _get_stop_words()
    filtered = [t for t in tokens if t not in stop_words]
    return filtered if filtered else tokens


def _bm25_score_symmetric(tokens_a: list[str], tokens_b: list[str],
                           tokenize_fn=None) -> float:
    """Compute symmetric BM25 score using BI corpus for IDF, normalized via tanh.

    Builds a corpus from the BI questions + both input texts, then scores
    each text as a query against the other as a document.
    """
    if tokenize_fn is None:
        tokenize_fn = _tokenize
    corpus_tokens = _load_corpus_tokens(tokenize_fn)

    # Add both input texts as documents to the corpus
    idx_a = len(corpus_tokens)
    idx_b = idx_a + 1
    all_docs = corpus_tokens + [tokens_a, tokens_b]

    bm25 = BM25Okapi(all_docs)

    # Direction A→B: A is query, score of doc B
    scores_a = bm25.get_scores(tokens_a)
    score_ab = scores_a[idx_b]

    # Direction B→A: B is query, score of doc A
    scores_b = bm25.get_scores(tokens_b)
    score_ba = scores_b[idx_a]

    avg_score = (score_ab + score_ba) / 2.0
    # Normalize via tanh to [0, 1]
    return math.tanh(avg_score / 3.0)


def _bert_score(text_a: str, text_b: str) -> float:
    """Compute BERT cosine similarity using MiniLM."""
    from .base import cosine_sim
    model = _get_minilm()
    embeddings = model.encode([text_a, text_b])
    return clamp_score(cosine_sim(embeddings[0], embeddings[1]))


def bm25_only(text_a: str, text_b: str) -> float:
    """3a: Pure BM25 (no semantic), raw tokens."""
    tokens_a = _tokenize(text_a)
    tokens_b = _tokenize(text_b)
    return clamp_score(_bm25_score_symmetric(tokens_a, tokens_b))


def bm25_stopwords(text_a: str, text_b: str) -> float:
    """3b: BM25 + stop word removal."""
    def tokenize_sw(text):
        return _remove_stopwords(_tokenize(text))
    tokens_a = tokenize_sw(text_a)
    tokens_b = tokenize_sw(text_b)
    return clamp_score(_bm25_score_symmetric(tokens_a, tokens_b, tokenize_fn=tokenize_sw))


def hybrid_raw(text_a: str, text_b: str) -> float:
    """3c: 0.7 * BERT + 0.3 * BM25 (raw tokens)."""
    bert = _bert_score(text_a, text_b)
    tokens_a = _tokenize(text_a)
    tokens_b = _tokenize(text_b)
    bm25 = _bm25_score_symmetric(tokens_a, tokens_b)
    return clamp_score(0.7 * bert + 0.3 * bm25)


def hybrid_stopwords(text_a: str, text_b: str) -> float:
    """3d: 0.7 * BERT + 0.3 * BM25 (stop words removed for BM25)."""
    bert = _bert_score(text_a, text_b)
    def tokenize_sw(text):
        return _remove_stopwords(_tokenize(text))
    tokens_a = tokenize_sw(text_a)
    tokens_b = tokenize_sw(text_b)
    bm25 = _bm25_score_symmetric(tokens_a, tokens_b, tokenize_fn=tokenize_sw)
    return clamp_score(0.7 * bert + 0.3 * bm25)
