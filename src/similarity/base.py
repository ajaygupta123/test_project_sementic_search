"""Shared utilities for similarity approaches."""

import numpy as np


def clamp_score(score: float) -> float:
    """Clamp a similarity score to [0.0, 1.0]."""
    return float(max(0.0, min(1.0, score)))


def cosine_sim(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
