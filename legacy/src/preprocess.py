from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from .io_utils import write_jsonl


FIELD_ALIASES = {
    "user_id": ["user_id", "userid", "uid", "user", "speaker_id", "author_id", "response_user_id"],
    "context": ["context", "post", "query", "message", "source", "input", "utterance", "question"],
    "response": ["response", "reply", "answer", "target", "completion", "comment"],
    "time": ["time", "timestamp", "created_at", "date"],
}

PCHATBOT_COLUMNS = ["post", "post_user_id", "post_timestamp", "response", "response_user_id", "response_timestamp"]


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"@[^\s:：]+", "", text)
    text = re.sub(r"#([^#]+)#", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
    text = re.sub(r"([!?！？。])\1{2,}", r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_valid_text(text: str, min_len: int = 5, max_len: int = 800) -> bool:
    if not min_len <= len(text) <= max_len:
        return False
    if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", text):
        return False
    if re.fullmatch(r"[\W_]+", text):
        return False
    ad_patterns = ["加微信", "扫码", "代购", "优惠券", "点击链接", "私信领取"]
    return not any(pattern in text for pattern in ad_patterns)


def _pick(row: dict, canonical: str, explicit: str | None = None):
    if explicit and explicit in row:
        return row.get(explicit)
    for alias in FIELD_ALIASES[canonical]:
        if alias in row:
            return row.get(alias)
    return None


def normalize_record(
    row: dict,
    user_field: str | None = None,
    context_field: str | None = None,
    response_field: str | None = None,
    time_field: str | None = None,
) -> dict | None:
    user_id = str(_pick(row, "user_id", user_field) or "").strip()
    context = clean_text(_pick(row, "context", context_field) or "")
    response = clean_text(_pick(row, "response", response_field) or "")
    time = str(_pick(row, "time", time_field) or "")
    if not user_id or not is_valid_text(response):
        return None
    if not context:
        context = "无显式上下文"
    pair_hash = hashlib.sha1(f"{context}\0{response}".encode("utf-8")).hexdigest()
    return {
        "user_id": user_id,
        "time": time,
        "context": context,
        "response": response,
        "pair_hash": pair_hash,
    }


def _load_pchatbot_tsv(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            row = dict(zip(PCHATBOT_COLUMNS, parts[:6]))
            records.append(
                {
                    "context": row["post"],
                    "post_user_id": row["post_user_id"],
                    "time": row["response_timestamp"],
                    "response": row["response"],
                    "response_user_id": row["response_user_id"],
                }
            )
    return records


def load_raw_records(path: str | Path, raw_format: str = "auto") -> list[dict]:
    path = Path(path)
    suffix = path.suffix.lower()
    if raw_format == "pchatbot-tsv":
        return _load_pchatbot_tsv(path)
    if suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, list):
            return value
        for key in ("data", "rows", "records"):
            if isinstance(value.get(key), list):
                return value[key]
        raise ValueError("JSON中未找到列表数据")
    if suffix == ".tsv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            sample = handle.readline()
        if "\t" in sample and not any(name in sample.lower() for name in ["user_id", "response_user_id", "context", "response"]):
            return _load_pchatbot_tsv(path)
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle, delimiter=delimiter))
    if suffix in {".txt", ".release_ver", ""}:
        return _load_pchatbot_tsv(path)
    raise ValueError("支持的原始格式：jsonl/json/csv/tsv，或官方Pchatbot六列TSV")


def preprocess_records(records: list[dict], **field_map) -> tuple[list[dict], list[dict]]:
    normalized = []
    seen_pairs = set()
    for row in records:
        item = normalize_record(row, **field_map)
        if not item or item["pair_hash"] in seen_pairs:
            continue
        seen_pairs.add(item["pair_hash"])
        normalized.append(item)

    grouped = defaultdict(list)
    for item in normalized:
        grouped[item["user_id"]].append(
            {"time": item["time"], "context": item["context"], "response": item["response"]}
        )
    user_history = [
        {"user_id": user_id, "history": sorted(history, key=lambda x: x.get("time", ""))}
        for user_id, history in grouped.items()
    ]
    train_pairs = [
        {"user_id": item["user_id"], "time": item["time"], "context": item["context"], "response": item["response"]}
        for item in normalized
    ]
    return user_history, train_pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="清洗Pchatbot并按用户聚合历史")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--user-field")
    parser.add_argument("--context-field")
    parser.add_argument("--response-field")
    parser.add_argument("--time-field")
    parser.add_argument("--raw-format", default="auto", choices=["auto", "pchatbot-tsv"], help="官方Pchatbot解压文件可指定 pchatbot-tsv")
    args = parser.parse_args()
    records = load_raw_records(args.input, raw_format=args.raw_format)
    histories, pairs = preprocess_records(
        records,
        user_field=args.user_field,
        context_field=args.context_field,
        response_field=args.response_field,
        time_field=args.time_field,
    )
    output_dir = Path(args.output_dir)
    write_jsonl(output_dir / "user_history.jsonl", histories)
    write_jsonl(output_dir / "train_pairs.jsonl", pairs)
    print(f"有效用户：{len(histories)}；有效对话对：{len(pairs)}")


if __name__ == "__main__":
    main()
