from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, f1_score

from .debate_analyzer import analyze_debate
from .io_utils import read_json, read_jsonl, write_json, write_jsonl


def export_annotation_template(log_path: str | Path, output_path: str | Path) -> list[dict]:
    payload = read_json(log_path)
    debate = payload.get("debate", payload)
    analysis = payload.get("analysis") or analyze_debate(debate)
    rows = []
    for speech, argument in zip(debate.get("speeches", []), analysis.get("arguments", [])):
        rows.append({
            "item_id": f"{speech.get('round')}-{speech.get('agent_id')}",
            "content": speech.get("content", ""),
            "emotion_pred": speech.get("emotion", {}).get("label", ""),
            "stance_pred": argument.get("stance", ""),
            "claim_pred": argument.get("claim", ""),
            "reason_pred": argument.get("reason"),
            "reply_to_pred": argument.get("reply_to"),
            "emotion_gold": "",
            "stance_gold": "",
            "claim_correct": None,
            "reason_correct": None,
            "reply_to_correct": None,
            "annotator": "",
            "notes": "",
        })
    write_jsonl(output_path, rows)
    return rows


def score_annotations(path: str | Path) -> dict:
    rows = read_jsonl(path)
    result = {"sample_count": len(rows)}
    for field in ["emotion", "stance"]:
        usable = [row for row in rows if row.get(f"{field}_gold")]
        if usable:
            gold = [row[f"{field}_gold"] for row in usable]
            pred = [row[f"{field}_pred"] for row in usable]
            labels = sorted(set(gold) | set(pred))
            result[field] = {
                "sample_count": len(usable),
                "accuracy": round(float(accuracy_score(gold, pred)), 4),
                "macro_f1": round(float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0)), 4),
                "classification_report": classification_report(gold, pred, labels=labels, output_dict=True, zero_division=0),
            }
    for field in ["claim_correct", "reason_correct", "reply_to_correct"]:
        values = [bool(row[field]) for row in rows if row.get(field) is not None]
        if values:
            result[field] = {"sample_count": len(values), "accuracy": round(sum(values) / len(values), 4)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="导出或评分多Agent讨论人工标注数据")
    parser.add_argument("--log", help="辩论日志JSON，用于导出标注模板")
    parser.add_argument("--annotations", help="已完成人工标注的JSONL，用于评分")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.log:
        rows = export_annotation_template(args.log, args.output)
        print(f"已导出 {len(rows)} 条标注样本：{args.output}")
    elif args.annotations:
        result = score_annotations(args.annotations)
        write_json(args.output, result)
        print(f"人工评测结果已保存：{args.output}")
    else:
        parser.error("必须提供 --log 或 --annotations")


if __name__ == "__main__":
    main()
