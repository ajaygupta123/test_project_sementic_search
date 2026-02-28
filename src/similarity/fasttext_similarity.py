"""Approach 1: Word-vector-based semantic similarity with stepwise ablation.

Uses word-level embeddings with 4 pooling strategies [avg, min, max, sum]
concatenated into a single vector per sentence.

Tries to use FastText pre-trained model (300-dim) via gensim first.
Falls back to MiniLM word-level embeddings (384-dim) if FastText is unavailable.

Variants:
  1a: Base - raw word vectors, no preprocessing
  1b: + stop word removal
  1c: + lemmatization
  1d: + spelling demonstration
"""

import numpy as np

from .base import clamp_score, cosine_sim

_word_model = None
_model_type = None  # "fasttext" or "minilm"


def _get_word_model():
    """Get a word vector model: try FastText first, fall back to MiniLM."""
    global _word_model, _model_type
    if _word_model is not None:
        return _word_model, _model_type

    # Try FastText via gensim
    try:
        import gensim.downloader as api
        _word_model = api.load("fasttext-wiki-news-subwords-300")
        _model_type = "fasttext"
        return _word_model, _model_type
    except Exception:
        pass

    # Fall back to MiniLM for word-level embeddings
    from sentence_transformers import SentenceTransformer
    _word_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    _model_type = "minilm"
    return _word_model, _model_type


def _get_stop_words() -> frozenset:
    from .preprocessing import ENGLISH_STOP_WORDS
    return ENGLISH_STOP_WORDS


def _tokenize(text: str) -> list[str]:
    """Simple whitespace tokenization with lowercasing."""
    return text.lower().split()


def _get_word_vectors(tokens: list[str]) -> list[np.ndarray]:
    """Get vectors for individual words."""
    model, model_type = _get_word_model()
    if model_type == "fasttext":
        vectors = []
        for token in tokens:
            if token in model:
                vectors.append(model[token])
        return vectors
    else:
        # MiniLM: encode each word separately
        if not tokens:
            return []
        embeddings = model.encode(tokens)
        return [embeddings[i] for i in range(len(tokens))]


def _text_to_vector(tokens: list[str]) -> np.ndarray:
    """Convert tokens to a vector via 4-pool concatenation.

    For each token, get word vector (300-dim for FastText, 384-dim for MiniLM).
    Compute [avg, min, max, sum] across all token vectors.
    Concatenate into a single sentence vector.
    """
    vectors = _get_word_vectors(tokens)
    if not vectors:
        _, model_type = _get_word_model()
        dim = 300 if model_type == "fasttext" else 384
        return np.zeros(dim * 4)
    mat = np.array(vectors)
    avg = np.mean(mat, axis=0)
    min_pool = np.min(mat, axis=0)
    max_pool = np.max(mat, axis=0)
    sum_pool = np.sum(mat, axis=0)
    return np.concatenate([avg, min_pool, max_pool, sum_pool])


def fasttext_base(text_a: str, text_b: str) -> float:
    """1a: Raw word vectors, no preprocessing."""
    tokens_a = _tokenize(text_a)
    tokens_b = _tokenize(text_b)
    vec_a = _text_to_vector(tokens_a)
    vec_b = _text_to_vector(tokens_b)
    return clamp_score(cosine_sim(vec_a, vec_b))


def fasttext_stopwords(text_a: str, text_b: str) -> float:
    """1b: + stop word removal."""
    stop_words = _get_stop_words()
    tokens_a = [t for t in _tokenize(text_a) if t not in stop_words]
    tokens_b = [t for t in _tokenize(text_b) if t not in stop_words]
    if not tokens_a:
        tokens_a = _tokenize(text_a)
    if not tokens_b:
        tokens_b = _tokenize(text_b)
    vec_a = _text_to_vector(tokens_a)
    vec_b = _text_to_vector(tokens_b)
    return clamp_score(cosine_sim(vec_a, vec_b))


def fasttext_lemmatized(text_a: str, text_b: str) -> float:
    """1c: + stop word removal + lemmatization."""
    from .preprocessing import simple_lemmatize
    stop_words = _get_stop_words()
    tokens_a = [simple_lemmatize(t) for t in _tokenize(text_a) if t not in stop_words]
    tokens_b = [simple_lemmatize(t) for t in _tokenize(text_b) if t not in stop_words]
    if not tokens_a:
        tokens_a = _tokenize(text_a)
    if not tokens_b:
        tokens_b = _tokenize(text_b)
    vec_a = _text_to_vector(tokens_a)
    vec_b = _text_to_vector(tokens_b)
    return clamp_score(cosine_sim(vec_a, vec_b))


def fasttext_spelling(text_a: str, text_b: str) -> float:
    """1d: Same as 1c but demonstrates misspelling robustness.

    FastText handles misspellings via subword embeddings.
    MiniLM fallback also handles via WordPiece tokenization.
    """
    return fasttext_lemmatized(text_a, text_b)
