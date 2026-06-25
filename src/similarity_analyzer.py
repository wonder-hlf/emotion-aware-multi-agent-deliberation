from __future__ import annotations

import math
from collections import Counter

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:  # pragma: no cover
    TfidfVectorizer = None
    cosine_similarity = None

from .text_preprocess import tokenize


def _agent_texts(speeches: list[dict]) -> tuple[list[str], list[str]]:
    grouped: dict[str, list[str]] = {}
    for speech in speeches:
        grouped.setdefault(speech["agent"], []).append(speech["content"])
    agents = list(grouped)
    texts = [" ".join(grouped[agent]) for agent in agents]
    return agents, texts


def _manual_cosine_matrix(texts: list[str]) -> list[list[float]]:
    vectors = [Counter(tokenize(text)) for text in texts]
    matrix = []
    for a in vectors:
        row = []
        for b in vectors:
            dot = sum(a[token] * b[token] for token in set(a) | set(b))
            norm_a = math.sqrt(sum(value * value for value in a.values()))
            norm_b = math.sqrt(sum(value * value for value in b.values()))
            row.append(round(dot / (norm_a * norm_b), 3) if norm_a and norm_b else 0.0)
        matrix.append(row)
    return matrix


def similarity_matrix(speeches: list[dict]) -> tuple[list[str], list[list[float]]]:
    agents, texts = _agent_texts(speeches)
    if not texts:
        return [], []
    if TfidfVectorizer is None or cosine_similarity is None:
        return agents, _manual_cosine_matrix(texts)

    vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None)
    tfidf = vectorizer.fit_transform(texts)
    matrix = cosine_similarity(tfidf)
    return agents, [[round(float(value), 3) for value in row] for row in matrix]
