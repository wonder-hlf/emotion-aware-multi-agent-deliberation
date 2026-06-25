from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .io_utils import write_json, write_jsonl


LABELS = ["neutral", "happy", "angry", "sad", "fear", "surprise"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}


def clean_weibo_text(text: str, keep_emoji_tokens: bool = True) -> str:
    text = str(text or "")
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"//@[^:：\s]+[:：]?", "", text)
    text = re.sub(r"@[^\s:：]+", "", text)
    text = re.sub(r"#([^#]+)#", r"\1", text)
    if not keep_emoji_tokens:
        text = re.sub(r"\[[^\[\]]{1,12}\]", "", text)
    text = re.sub(r"([!?！？。])\1{2,}", r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


def read_smp_file(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix.lower() == ".txt":
        raw = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("读取XLSX需要安装 pandas 和 openpyxl/xlrd") from exc
        raw = pd.read_excel(path).to_dict("records")
    else:
        raise ValueError(f"不支持的数据格式：{path.suffix}")

    rows = []
    for row in raw:
        text = clean_weibo_text(row.get("content", row.get("文本", "")))
        label = str(row.get("label", row.get("情绪标签", ""))).strip()
        if text and label in LABEL2ID:
            rows.append({
                "id": str(row.get("id", row.get("数据编号", ""))),
                "text": text,
                "label": label,
                "label_id": LABEL2ID[label],
                "source_file": path.name,
            })
    return rows


def build_processed_dataset(paths: list[str], split: str) -> tuple[list[dict], dict]:
    rows = []
    for path in paths:
        rows.extend(read_smp_file(path))
    lengths = [len(row["text"]) for row in rows]
    stats = {
        "split": split,
        "sample_count": len(rows),
        "label_distribution": dict(Counter(row["label"] for row in rows)),
        "avg_text_length": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        "max_text_length": max(lengths, default=0),
        "source_files": paths,
    }
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="统一处理SMP2020-EWECT TXT/XLSX数据")
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--valid", nargs="+", required=True)
    parser.add_argument("--output-dir", default="data/processed/emotion_model_data")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    train_rows, train_stats = build_processed_dataset(args.train, "train")
    valid_rows, valid_stats = build_processed_dataset(args.valid, "valid")
    write_jsonl(output_dir / "smp_train.jsonl", train_rows)
    write_jsonl(output_dir / "smp_valid.jsonl", valid_rows)
    write_json(output_dir / "emotion_label_map.json", LABEL2ID)
    write_json(output_dir / "emotion_train_stats.json", {"train": train_stats, "valid": valid_stats})
    print(json.dumps({"train": train_stats, "valid": valid_stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
