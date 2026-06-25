from __future__ import annotations

from .text_preprocess import tokenize


def token_jaccard(left: str, right: str) -> float:
    left_tokens = set(tokenize(left))
    right_tokens = set(tokenize(right))
    if not left_tokens and not right_tokens:
        return 1.0
    return len(left_tokens & right_tokens) / max(1, len(left_tokens | right_tokens))


def max_history_similarity(content: str, debate_history: list[dict]) -> float:
    if not debate_history:
        return 0.0
    return max(token_jaccard(content, item.get("content", "")) for item in debate_history)


def repeated_openings(debate_history: list[dict], limit: int = 8) -> list[str]:
    openings = []
    for item in debate_history:
        content = item.get("content", "").strip()
        if content:
            openings.append(content[:28])
    return openings[-limit:]
