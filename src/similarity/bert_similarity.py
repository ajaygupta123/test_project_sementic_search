"""Approach 2: BERT-based semantic similarity with stepwise ablation.

Variants:
  2a: MiniLM raw - baseline BERT
  2b: mpnet raw - better model
  2c: MiniLM preprocessed - lowercase + stop word removal
  2d: MiniLM normalized - query structure normalization
"""

import re

from .base import clamp_score, cosine_sim

# Lazy-loaded model singletons
_minilm_model = None
_mpnet_model = None


def _get_minilm():
    global _minilm_model
    if _minilm_model is None:
        from sentence_transformers import SentenceTransformer
        _minilm_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _minilm_model


def _get_mpnet():
    global _mpnet_model
    if _mpnet_model is None:
        from sentence_transformers import SentenceTransformer
        _mpnet_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    return _mpnet_model


def _encode_and_compare(model, text_a: str, text_b: str) -> float:
    embeddings = model.encode([text_a, text_b])
    return clamp_score(cosine_sim(embeddings[0], embeddings[1]))


def _preprocess(text: str) -> str:
    """Lowercase and remove stop words."""
    from .preprocessing import ENGLISH_STOP_WORDS
    text = text.lower()
    tokens = text.split()
    filtered = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    return " ".join(filtered) if filtered else text


# Normalization patterns for BI queries
_NORMALIZATION_PATTERNS = [
    (r"(?i)how many (.+?) do I have", r"\1 count"),
    (r"(?i)what is my total (.+)", r"total \1"),
    (r"(?i)what is the (.+)", r"\1"),
    (r"(?i)show me (.+)", r"\1"),
    (r"(?i)how much (.+?) do I have", r"\1 amount"),
    (r"(?i)what are my (.+)", r"\1"),
]


def _normalize_query(text: str) -> str:
    """Normalize query structure to reduce phrasing variance."""
    for pattern, replacement in _NORMALIZATION_PATTERNS:
        result = re.sub(pattern, replacement, text)
        if result != text:
            return result.strip()
    return text


def bert_minilm_raw(text_a: str, text_b: str) -> float:
    """2a: MiniLM-L6-v2 (384-dim), raw text input."""
    return _encode_and_compare(_get_minilm(), text_a, text_b)


def bert_mpnet_raw(text_a: str, text_b: str) -> float:
    """2b: all-mpnet-base-v2 (768-dim), raw text input."""
    return _encode_and_compare(_get_mpnet(), text_a, text_b)


def bert_minilm_preprocessed(text_a: str, text_b: str) -> float:
    """2c: MiniLM + lowercase + stop word removal."""
    return _encode_and_compare(_get_minilm(), _preprocess(text_a), _preprocess(text_b))


def bert_minilm_normalized(text_a: str, text_b: str) -> float:
    """2d: MiniLM + query normalization."""
    return _encode_and_compare(_get_minilm(), _normalize_query(text_a), _normalize_query(text_b))
