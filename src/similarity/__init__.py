"""Semantic similarity package - 4-approach comparison.

Exports all approach functions and an APPROACHES registry for benchmarking.
Backward compatible: `from similarity import semantic_similarity` still works.
"""

from .bert_similarity import (
    bert_minilm_raw,
    bert_mpnet_raw,
    bert_minilm_preprocessed,
    bert_minilm_normalized,
)
from .openai_similarity import openai_raw, openai_preprocessed
from .fasttext_similarity import (
    fasttext_base,
    fasttext_stopwords,
    fasttext_lemmatized,
    fasttext_spelling,
)
from .hybrid_similarity import (
    bm25_only,
    bm25_stopwords,
    hybrid_raw,
    hybrid_stopwords,
)
from .tfidf_similarity import tfidf_naive, tfidf_stemmed, tfidf_weighted
from .ensemble_similarity import (
    ensemble_weighted_avg,
    ensemble_bert_consensus,
    ensemble_triple,
    ensemble_gated,
    ensemble_min_veto,
    ensemble_geo_mean,
)

# Registry of all approaches for benchmarking
APPROACHES = {
    # Approach 1: FastText (stepwise)
    "1a: FastText base (no preprocessing)": fasttext_base,
    "1b: FastText + stop words removed": fasttext_stopwords,
    "1c: FastText + stopwords + lemmatize": fasttext_lemmatized,
    "1d: FastText + spelling (subword)": fasttext_spelling,
    # Approach 2: BERT (stepwise)
    "2a: BERT MiniLM (raw)": bert_minilm_raw,
    "2b: BERT mpnet (raw)": bert_mpnet_raw,
    "2c: BERT MiniLM (preprocessed)": bert_minilm_preprocessed,
    "2d: BERT MiniLM (normalized)": bert_minilm_normalized,
    # Approach 2b: OpenAI (stepwise)
    "2e: OpenAI embeddings (raw)": openai_raw,
    "2f: OpenAI embeddings (preprocessed)": openai_preprocessed,
    # Approach 3: Hybrid (stepwise)
    "3a: BM25 only (raw)": bm25_only,
    "3b: BM25 + stop words removed": bm25_stopwords,
    "3c: Hybrid BERT+BM25 (raw)": hybrid_raw,
    "3d: Hybrid BERT+BM25 (stopwords)": hybrid_stopwords,
    # Approach 4: Weighted TF-IDF (stepwise)
    "4a: Naive TF-IDF cosine": tfidf_naive,
    "4b: TF-IDF + corpus + stemming": tfidf_stemmed,
    "4c: Weighted Soft-Match TF-IDF": tfidf_weighted,
    # Approach 5: Ensemble (combining approaches)
    "5a: Ensemble weighted avg (2d+4c)": ensemble_weighted_avg,
    "5b: Ensemble BERT consensus (2d+2b)": ensemble_bert_consensus,
    "5c: Ensemble triple (2d+4c+1c)": ensemble_triple,
    "5d: Ensemble gated (4c gates 2d)": ensemble_gated,
    "5e: Ensemble min-veto (2d,4c)": ensemble_min_veto,
    "5f: Ensemble optimized geo-mean": ensemble_geo_mean,
}

# Backward compatibility
semantic_similarity = bert_minilm_raw
