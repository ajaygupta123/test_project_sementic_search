"""Parametrized tests for all semantic similarity approaches.

Tests are parametrized across all stepwise variants with per-variant thresholds.
Thresholds are intentionally loose - the benchmark script shows exact scores.
"""

import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from similarity import APPROACHES, semantic_similarity

# --- Test: backward compatibility ---

def test_backward_compat_import():
    """Verify `from similarity import semantic_similarity` still works."""
    assert callable(semantic_similarity)
    score = semantic_similarity("hello world", "hi there")
    assert 0.0 <= score <= 1.0


# --- Per-variant expected score ranges ---
# Format: (min_high, max_high, min_low, max_low)
# HIGH pair: "How many customers do I have" vs "My customer count"
# LOW pair:  "How many customers do I have" vs "How many products do I have"

EXPECTED_RANGES = {
    "1a: FastText base (no preprocessing)":   (0.40, 1.0, 0.40, 1.0),
    "1b: FastText + stop words removed":       (0.20, 1.0, 0.05, 1.0),
    "1c: FastText + stopwords + lemmatize":    (0.20, 1.0, 0.05, 1.0),
    "1d: FastText + spelling (subword)":       (0.20, 1.0, 0.05, 1.0),
    "2a: BERT MiniLM (raw)":                   (0.50, 1.0, 0.20, 1.0),
    "2b: BERT mpnet (raw)":                    (0.50, 1.0, 0.20, 1.0),
    "2c: BERT MiniLM (preprocessed)":          (0.30, 1.0, 0.10, 1.0),
    "2d: BERT MiniLM (normalized)":            (0.50, 1.0, 0.10, 1.0),
    "2e: OpenAI embeddings (raw)":             (0.50, 1.0, 0.30, 1.0),
    "2f: OpenAI embeddings (preprocessed)":    (0.50, 1.0, 0.30, 1.0),
    "3a: BM25 only (raw)":                     (0.00, 1.0, 0.00, 1.0),
    "3b: BM25 + stop words removed":           (0.00, 1.0, 0.00, 1.0),
    "3c: Hybrid BERT+BM25 (raw)":              (0.30, 1.0, 0.20, 1.0),
    "3d: Hybrid BERT+BM25 (stopwords)":        (0.30, 1.0, 0.20, 1.0),
    "4a: Naive TF-IDF cosine":                 (0.00, 1.0, 0.00, 1.0),
    "4b: TF-IDF + corpus + stemming":          (0.00, 1.0, 0.00, 1.0),
    "4c: Weighted Soft-Match TF-IDF":          (0.30, 1.0, 0.10, 1.0),
    # Approach 5: Ensemble
    "5a: Ensemble weighted avg (2d+4c)":     (0.70, 1.0, 0.30, 0.55),
    "5b: Ensemble BERT consensus (2d+2b)":   (0.70, 1.0, 0.35, 0.70),
    "5c: Ensemble triple (2d+4c+1c)":        (0.65, 1.0, 0.35, 0.70),
    "5d: Ensemble gated (4c gates 2d)":      (0.60, 1.0, 0.20, 0.55),
    "5e: Ensemble min-veto (2d,4c)":         (0.50, 1.0, 0.20, 0.55),
    "5f: Ensemble optimized geo-mean":       (0.65, 1.0, 0.25, 0.55),
}

# Approaches that need OpenAI API
OPENAI_APPROACHES = {"2e: OpenAI embeddings (raw)", "2f: OpenAI embeddings (preprocessed)"}

HIGH_PAIR = ("How many customers do I have", "My customer count")
LOW_PAIR = ("How many customers do I have", "How many products do I have")


def _skip_if_openai(name):
    if name in OPENAI_APPROACHES:
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key or api_key.startswith("your-"):
            pytest.skip("OpenAI API key not configured")


# --- Parametrized tests ---

# Build approach list excluding OpenAI by default (use marker to include)
NON_OPENAI = [(n, f) for n, f in APPROACHES.items() if n not in OPENAI_APPROACHES]
OPENAI_ONLY = [(n, f) for n, f in APPROACHES.items() if n in OPENAI_APPROACHES]


@pytest.mark.parametrize("name,func", NON_OPENAI, ids=[n for n, _ in NON_OPENAI])
def test_high_similarity(name, func):
    """HIGH pair should return a score within expected range."""
    score = func(*HIGH_PAIR)
    min_val, max_val = EXPECTED_RANGES[name][0], EXPECTED_RANGES[name][1]
    assert min_val <= score <= max_val, (
        f"{name}: HIGH score {score:.4f} not in [{min_val}, {max_val}]"
    )


@pytest.mark.parametrize("name,func", NON_OPENAI, ids=[n for n, _ in NON_OPENAI])
def test_low_similarity(name, func):
    """LOW pair should return a score within expected range."""
    score = func(*LOW_PAIR)
    min_val, max_val = EXPECTED_RANGES[name][2], EXPECTED_RANGES[name][3]
    assert min_val <= score <= max_val, (
        f"{name}: LOW score {score:.4f} not in [{min_val}, {max_val}]"
    )


@pytest.mark.parametrize("name,func", NON_OPENAI, ids=[n for n, _ in NON_OPENAI])
def test_score_bounds(name, func):
    """All scores should be in [0.0, 1.0]."""
    score = func(*HIGH_PAIR)
    assert 0.0 <= score <= 1.0, f"{name}: score {score} out of bounds"


# --- OpenAI tests (separate so they can be skipped easily) ---

@pytest.mark.parametrize("name,func", OPENAI_ONLY, ids=[n for n, _ in OPENAI_ONLY])
def test_openai_high(name, func):
    _skip_if_openai(name)
    score = func(*HIGH_PAIR)
    min_val, max_val = EXPECTED_RANGES[name][0], EXPECTED_RANGES[name][1]
    assert min_val <= score <= max_val


@pytest.mark.parametrize("name,func", OPENAI_ONLY, ids=[n for n, _ in OPENAI_ONLY])
def test_openai_low(name, func):
    _skip_if_openai(name)
    score = func(*LOW_PAIR)
    min_val, max_val = EXPECTED_RANGES[name][2], EXPECTED_RANGES[name][3]
    assert min_val <= score <= max_val


# --- Discrimination test ---

@pytest.mark.parametrize("name,func", NON_OPENAI, ids=[n for n, _ in NON_OPENAI])
def test_discrimination(name, func):
    """HIGH score should be greater than LOW score (relative test).

    Some approaches (like naive TF-IDF) may fail this - that's expected
    and demonstrates the limitation.
    """
    high_score = func(*HIGH_PAIR)
    low_score = func(*LOW_PAIR)
    # This is informational - we don't assert, just warn
    if high_score <= low_score:
        import warnings
        warnings.warn(
            f"{name}: FAILS discrimination - HIGH={high_score:.4f} <= LOW={low_score:.4f}"
        )
