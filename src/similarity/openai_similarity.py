"""Approach 2b: OpenAI embedding-based semantic similarity.

Variants:
  2e: OpenAI raw - text-embedding-3-small baseline
  2f: OpenAI preprocessed - + lowercase + normalization
"""

import os

import numpy as np
from dotenv import load_dotenv

from .base import clamp_score, cosine_sim

load_dotenv()

_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _client


def _get_embeddings(texts: list[str], model: str = "text-embedding-3-small") -> list[np.ndarray]:
    """Batch embed texts in a single API call."""
    client = _get_client()
    response = client.embeddings.create(input=texts, model=model)
    return [np.array(item.embedding) for item in response.data]


def _preprocess(text: str) -> str:
    """Lowercase and basic normalization."""
    import re
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return text


def openai_raw(text_a: str, text_b: str) -> float:
    """2e: text-embedding-3-small (1536-dim), raw text."""
    embeddings = _get_embeddings([text_a, text_b])
    return clamp_score(cosine_sim(embeddings[0], embeddings[1]))


def openai_preprocessed(text_a: str, text_b: str) -> float:
    """2f: text-embedding-3-small + preprocessing."""
    embeddings = _get_embeddings([_preprocess(text_a), _preprocess(text_b)])
    return clamp_score(cosine_sim(embeddings[0], embeddings[1]))
