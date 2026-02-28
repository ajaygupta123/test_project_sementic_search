"""Shared preprocessing utilities with built-in stop words.

Avoids dependency on NLTK data downloads by embedding the English stop words
list and using a simple suffix-stripping stemmer.
"""

import re

# English stop words (from NLTK's stopwords corpus)
ENGLISH_STOP_WORDS = frozenset({
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself",
    "she", "her", "hers", "herself", "it", "its", "itself", "they", "them",
    "their", "theirs", "themselves", "what", "which", "who", "whom", "this",
    "that", "these", "those", "am", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "having", "do", "does", "did", "doing",
    "a", "an", "the", "and", "but", "if", "or", "because", "as", "until",
    "while", "of", "at", "by", "for", "with", "about", "against", "between",
    "through", "during", "before", "after", "above", "below", "to", "from",
    "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "all", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too",
    "very", "s", "t", "can", "will", "just", "don", "should", "now", "d",
    "ll", "m", "o", "re", "ve", "y", "ain", "aren", "couldn", "didn",
    "doesn", "hadn", "hasn", "haven", "isn", "ma", "mightn", "mustn",
    "needn", "shan", "shouldn", "wasn", "weren", "won", "wouldn",
})


def get_stop_words() -> frozenset:
    """Return the English stop words set."""
    return ENGLISH_STOP_WORDS


def tokenize(text: str) -> list[str]:
    """Simple whitespace tokenization with lowercasing."""
    return text.lower().split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Remove stop words from token list. Returns original if all would be removed."""
    filtered = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    return filtered if filtered else tokens


def simple_lemmatize(word: str) -> str:
    """Simple suffix-based lemmatization for common English patterns.

    Handles: customers->customer, products->product, etc.
    """
    if len(word) <= 3:
        return word
    # Plural -ies -> -y (e.g., companies -> company)
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    # Plural -es -> drop (e.g., processes -> process)
    if word.endswith("es") and len(word) > 4:
        base = word[:-2]
        if base.endswith(("ss", "sh", "ch", "x", "z")):
            return base
    # Plural -s -> drop (e.g., customers -> customer)
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def stem(word: str) -> str:
    """Simple Porter-style stemmer for common suffixes."""
    if len(word) <= 3:
        return word
    # -ing
    if word.endswith("ing") and len(word) > 5:
        base = word[:-3]
        if base.endswith("e"):
            return base
        return base
    # -tion / -sion
    if word.endswith("tion") or word.endswith("sion"):
        return word[:-3]
    # -ment
    if word.endswith("ment") and len(word) > 5:
        return word[:-4]
    # -ness
    if word.endswith("ness") and len(word) > 5:
        return word[:-4]
    # -ly
    if word.endswith("ly") and len(word) > 4:
        return word[:-2]
    # -ed
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]
    # -er
    if word.endswith("er") and len(word) > 4:
        return word[:-2]
    # -est
    if word.endswith("est") and len(word) > 5:
        return word[:-3]
    # Plural
    return simple_lemmatize(word)
