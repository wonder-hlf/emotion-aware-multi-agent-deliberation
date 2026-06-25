from __future__ import annotations

import argparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .io_utils import read_jsonl


def retrieve_related_history(query: str, user_history: list[dict] | list[str], top_k: int = 5) -> list[dict]:
    texts = [item if isinstance(item, str) else f"{item.get('context', '')} {item.get('response', '')}" for item in user_history]
    texts = [text for text in texts if text.strip()]
    if not texts:
        return []
    corpus = texts + [query]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1)
    matrix = vectorizer.fit_transform(corpus)
    sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    order = sims.argsort()[::-1][:top_k]
    result = []
    for idx in order:
        original = user_history[idx]
        row = original if isinstance(original, dict) else {"context": "", "response": original}
        result.append({**row, "similarity": round(float(sims[idx]), 4)})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="测试单个用户相关历史检索")
    parser.add_argument("--history", default="data/processed/user_history.jsonl")
    parser.add_argument("--user-id", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    users = {row["user_id"]: row for row in read_jsonl(args.history)}
    result = retrieve_related_history(args.query, users[args.user_id]["history"], args.top_k)
    for item in result:
        print(item)


if __name__ == "__main__":
    main()
