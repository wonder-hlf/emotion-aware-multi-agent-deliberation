from __future__ import annotations

import argparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .io_utils import read_jsonl, write_json
from .persona_builder import persona_to_text


def select_diverse_agents(persona_rows: list[dict], count: int = 6) -> list[dict]:
    if len(persona_rows) <= count:
        selected = persona_rows
    else:
        texts = [persona_to_text(row.get("persona", {})) for row in persona_rows]
        matrix = TfidfVectorizer(analyzer="char", ngram_range=(2, 4)).fit_transform(texts)
        sims = cosine_similarity(matrix)
        selected_idx = [max(range(len(persona_rows)), key=lambda i: persona_rows[i].get("quality", {}).get("lexical_entropy", 0))]
        while len(selected_idx) < count:
            candidates = [i for i in range(len(persona_rows)) if i not in selected_idx]
            next_idx = min(candidates, key=lambda i: max(sims[i][j] for j in selected_idx))
            selected_idx.append(next_idx)
        selected = [persona_rows[i] for i in selected_idx]

    output = []
    for idx, row in enumerate(selected):
        output.append({
            "agent_id": chr(ord("A") + idx),
            "user_id": row["user_id"],
            "role_name": f"匿名PersonaAgent-{idx + 1}",
            "persona": row.get("persona", {}),
            "history": row.get("history_sample", row.get("history", [])),
            "quality": row.get("quality", {}),
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="从Persona用户中选择4/6个差异化Agent")
    parser.add_argument("--input", default="data/processed/persona.jsonl")
    parser.add_argument("--output", default="data/demo_agents/selected_agents.json")
    parser.add_argument("--count", type=int, choices=[4, 6], default=6)
    args = parser.parse_args()
    selected = select_diverse_agents(read_jsonl(args.input), args.count)
    write_json(args.output, selected)
    print(f"已选择 {len(selected)} 个差异化Agent：{args.output}")


if __name__ == "__main__":
    main()
