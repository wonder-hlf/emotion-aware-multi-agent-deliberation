from __future__ import annotations

import argparse
import math
from collections import Counter

from .io_utils import read_jsonl, write_jsonl
from .text_preprocess import tokenize


def user_quality_stats(user: dict) -> dict:
    responses = [item.get("response", "") for item in user.get("history", []) if item.get("response")]
    unique = list(dict.fromkeys(responses))
    lengths = [len(text) for text in unique]
    tokens = [token for text in unique for token in tokenize(text)]
    token_counts = Counter(tokens)
    total = sum(token_counts.values()) or 1
    entropy = -sum((count / total) * math.log(count / total + 1e-12) for count in token_counts.values())
    return {
        "speech_count": len(responses),
        "unique_count": len(unique),
        "avg_length": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        "duplicate_ratio": round(1 - len(unique) / len(responses), 4) if responses else 1,
        "lexical_entropy": round(entropy, 4),
    }


def filter_users(
    users: list[dict],
    min_speeches: int = 30,
    min_unique: int = 20,
    min_avg_length: float = 8,
    max_duplicate_ratio: float = 0.35,
) -> list[dict]:
    selected = []
    for user in users:
        stats = user_quality_stats(user)
        if (
            stats["speech_count"] >= min_speeches
            and stats["unique_count"] >= min_unique
            and stats["avg_length"] >= min_avg_length
            and stats["duplicate_ratio"] <= max_duplicate_ratio
        ):
            selected.append({**user, "quality": stats})
    return sorted(selected, key=lambda row: (row["quality"]["unique_count"], row["quality"]["lexical_entropy"]), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="筛选高质量匿名用户")
    parser.add_argument("--input", default="data/processed/user_history.jsonl")
    parser.add_argument("--output", default="data/processed/filtered_users.jsonl")
    parser.add_argument("--min-speeches", type=int, default=30)
    parser.add_argument("--min-unique", type=int, default=20)
    parser.add_argument("--min-avg-length", type=float, default=8)
    args = parser.parse_args()
    users = read_jsonl(args.input)
    selected = filter_users(users, args.min_speeches, args.min_unique, args.min_avg_length)
    write_jsonl(args.output, selected)
    print(f"筛选前：{len(users)}；筛选后：{len(selected)}")


if __name__ == "__main__":
    main()
