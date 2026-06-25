from .keyword_extractor import extract_keywords
from .text_preprocess import split_sentences, tokenize


def summarize_text(text: str, max_sentences: int = 3) -> str:
    """Extractive summary based on keyword coverage and sentence position."""
    sentences = split_sentences(text)
    if not sentences:
        return ""
    if len(sentences) <= max_sentences:
        return "".join(sentences)

    keywords = set(extract_keywords(text, top_k=12))
    scored = []
    for index, sentence in enumerate(sentences):
        tokens = tokenize(sentence)
        if not tokens:
            continue
        keyword_hits = sum(1 for token in tokens if token in keywords)
        density = keyword_hits / max(len(tokens), 1)
        position_bonus = 0.25 if index == 0 else 0.1 if index == len(sentences) - 1 else 0
        length_penalty = 0.15 if len(sentence) < 12 else 0
        scored.append((density + keyword_hits * 0.18 + position_bonus - length_penalty, index, sentence))

    selected = sorted(scored, reverse=True)[:max_sentences]
    selected_indexes = {item[1] for item in selected}
    return "".join(sentence for index, sentence in enumerate(sentences) if index in selected_indexes)
