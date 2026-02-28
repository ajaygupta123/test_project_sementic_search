"""Approach 4: TF-IDF based similarity with stepwise ablation.

Variants:
  4a: Naive TF-IDF cosine (fit on input pair only)
  4b: TF-IDF with BI corpus IDF weights + stemming
  4c: Weighted soft-match TF-IDF with word classification + embedding soft matching

The 4c variant implements:
  - 3-tier word classification: STRUCTURAL (dropped), QUANTIFIER (0.5x), ENTITY (2.0x)
  - Soft matching via sentence-transformer word embeddings
  - Harmonic mean of directional scores
"""

import json
import math
import os
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

from .base import clamp_score

# --- Word classification for 4c variant ---

STRUCTURAL_WORDS = {
    "how", "what", "which", "where", "when", "who", "why",
    "do", "does", "did", "is", "are", "was", "were", "am",
    "i", "my", "me", "we", "our", "you", "your",
    "have", "has", "had", "can", "could", "would", "should",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by",
    "show", "tell", "give", "get", "display", "list",
    "this", "that", "it", "its", "there",
}

QUANTIFIER_WORDS = {
    "many", "much", "total", "count", "number", "sum", "average", "avg",
    "mean", "median", "rate", "percentage", "percent", "ratio",
    "top", "bottom", "highest", "lowest", "most", "least",
    "all", "each", "every", "per",
}

_corpus_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "bi_corpus.json")

_minilm_model = None


def _get_minilm():
    global _minilm_model
    if _minilm_model is None:
        from sentence_transformers import SentenceTransformer
        _minilm_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _minilm_model


def _load_corpus() -> list[str]:
    with open(_corpus_path, "r") as f:
        return json.load(f)


def _stem(word: str) -> str:
    """Simple suffix-stripping stemmer."""
    from .preprocessing import stem
    return stem(word)


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _classify_word(word: str) -> str:
    """Classify a word into STRUCTURAL, QUANTIFIER, or ENTITY."""
    if word in STRUCTURAL_WORDS:
        return "STRUCTURAL"
    if word in QUANTIFIER_WORDS:
        return "QUANTIFIER"
    return "ENTITY"


def _compute_idf(corpus_tokens: list[list[str]]) -> dict[str, float]:
    """Compute IDF from a tokenized corpus."""
    n_docs = len(corpus_tokens)
    df = Counter()
    for doc_tokens in corpus_tokens:
        for word in set(doc_tokens):
            df[word] += 1
    idf = {}
    for word, count in df.items():
        idf[word] = math.log((n_docs + 1) / (count + 1)) + 1
    return idf


# --- Variant 4a: Naive TF-IDF ---

def tfidf_naive(text_a: str, text_b: str) -> float:
    """4a: Naive TF-IDF cosine - fit on input pair only, no corpus."""
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([text_a, text_b])
    score = sklearn_cosine(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return clamp_score(float(score))


# --- Variant 4b: TF-IDF + corpus + stemming ---

def tfidf_stemmed(text_a: str, text_b: str) -> float:
    """4b: TF-IDF with BI corpus for IDF weights + stemming."""
    corpus = _load_corpus()

    def stem_tokenizer(text):
        tokens = text.lower().split()
        return [_stem(t) for t in tokens]

    all_docs = corpus + [text_a, text_b]
    vectorizer = TfidfVectorizer(tokenizer=stem_tokenizer, token_pattern=None)
    tfidf_matrix = vectorizer.fit_transform(all_docs)
    # Compare only the last two (our input pair)
    idx_a = len(all_docs) - 2
    idx_b = len(all_docs) - 1
    score = sklearn_cosine(tfidf_matrix[idx_a:idx_a + 1], tfidf_matrix[idx_b:idx_b + 1])[0][0]
    return clamp_score(float(score))


# --- Variant 4c: Weighted soft-match TF-IDF ---

def _get_word_embeddings(words: list[str]) -> np.ndarray:
    """Get embeddings for individual words using MiniLM."""
    model = _get_minilm()
    return model.encode(words)


def _directional_score(
    tokens_a: list[str],
    tokens_b: list[str],
    idf: dict[str, float],
    embeddings_a: np.ndarray,
    embeddings_b: np.ndarray,
) -> float:
    """Compute directional soft-match score from A to B."""
    if not tokens_a or not tokens_b:
        return 0.0

    tier_multiplier = {"STRUCTURAL": 0.0, "QUANTIFIER": 0.5, "ENTITY": 2.0}
    total_weight = 0.0
    weighted_match = 0.0

    for i, word_a in enumerate(tokens_a):
        tier = _classify_word(word_a)
        if tier == "STRUCTURAL":
            continue
        word_idf = idf.get(word_a, 1.0)
        weight = word_idf * tier_multiplier[tier]
        total_weight += weight

        # Find best matching word in B via cosine similarity
        sims = sklearn_cosine(embeddings_a[i:i + 1], embeddings_b)[0]
        best_sim = float(np.max(sims))

        # Rescale: baseline 0.25, below = no match
        match_quality = max(0.0, (best_sim - 0.25) / 0.75)
        weighted_match += weight * match_quality

    if total_weight == 0.0:
        return 0.0
    return weighted_match / total_weight


def tfidf_weighted(text_a: str, text_b: str) -> float:
    """4c: Weighted soft-match TF-IDF with word classification + embeddings.

    Uses 3-tier word classification (STRUCTURAL/QUANTIFIER/ENTITY),
    embedding-based soft matching, and harmonic mean of directional scores.
    """
    # Load corpus for IDF computation
    corpus = _load_corpus()
    corpus_tokens = [_tokenize(doc) for doc in corpus]
    idf = _compute_idf(corpus_tokens)

    tokens_a = _tokenize(text_a)
    tokens_b = _tokenize(text_b)

    # Get word-level embeddings
    embeddings_a = _get_word_embeddings(tokens_a)
    embeddings_b = _get_word_embeddings(tokens_b)

    # Compute directional scores
    score_ab = _directional_score(tokens_a, tokens_b, idf, embeddings_a, embeddings_b)
    score_ba = _directional_score(tokens_b, tokens_a, idf, embeddings_b, embeddings_a)

    # Harmonic mean
    if score_ab + score_ba == 0:
        return 0.0
    harmonic = 2.0 * score_ab * score_ba / (score_ab + score_ba)
    return clamp_score(harmonic)
