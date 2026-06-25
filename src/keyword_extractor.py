from collections import Counter

from .text_preprocess import split_sentences, tokenize


def extract_keywords(text: str, top_k: int = 8) -> list[str]:
    """A compact TF-style keyword extractor with a sentence coverage bonus."""
    sentences = split_sentences(text)
    if not sentences:
        return []

    freq = Counter(tokenize(text))
    sentence_coverage: Counter[str] = Counter()
    for sentence in sentences:
        for token in set(tokenize(sentence)):
            sentence_coverage[token] += 1

    scores = {}
    for token, count in freq.items():
        scores[token] = count * 1.0 + sentence_coverage[token] * 0.7 + min(len(token), 6) * 0.08

    return [token for token, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]]
