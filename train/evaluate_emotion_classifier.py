from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.emotion_classifier import EmotionClassifier
from train.train_emotion_classifier import LABELS, deduplicate_rows, exclude_text_overlap, load_many


def evaluate(classifier: EmotionClassifier, rows: list[dict], segment_aware: bool) -> dict:
    labels = [row["label"] for row in rows]
    predictions = [classifier.predict(row["text"], segment_aware=segment_aware)["label"] for row in rows]
    return {
        "sample_count": len(rows),
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "macro_f1": round(float(f1_score(labels, predictions, labels=LABELS, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(labels, predictions, labels=LABELS, average="weighted", zero_division=0)), 4),
        "classification_report": classification_report(labels, predictions, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=LABELS).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="评估已保存情绪模型的真实部署推理策略")
    parser.add_argument("--model-dir", default="models/emotion_classifier")
    parser.add_argument("--train", nargs="+", default=["评测数据集/train/usual_train.txt", "评测数据集/train/virus_train.txt"])
    parser.add_argument("--usual-test", default="评测数据集/test（最终评测集）/真实评测集/usual_test_labeled.txt")
    parser.add_argument("--virus-test", default="评测数据集/test（最终评测集）/真实评测集/virus_test_labeled.txt")
    parser.add_argument("--output", default="outputs/experiments/emotion_deployment_evaluation.json")
    parser.add_argument("--keep-train-overlap", action="store_true")
    args = parser.parse_args()

    train_rows, _ = deduplicate_rows(load_many(args.train, clean=True))
    domains = {
        "usual_test": deduplicate_rows(load_many([args.usual_test], clean=True))[0],
        "virus_test": deduplicate_rows(load_many([args.virus_test], clean=True))[0],
    }
    if not args.keep_train_overlap:
        domains = {name: exclude_text_overlap(rows, train_rows)[0] for name, rows in domains.items()}
    domains["combined_test"] = domains["usual_test"] + domains["virus_test"]

    classifier = EmotionClassifier(args.model_dir)
    if not classifier.available:
        raise RuntimeError(f"未能从 {args.model_dir} 加载情绪模型")
    result = {
        "model_dir": args.model_dir,
        "selected_model": classifier.selected_model,
        "exclude_train_overlap": not args.keep_train_overlap,
        "whole_text": {name: evaluate(classifier, rows, segment_aware=False) for name, rows in domains.items()},
        "segment_aware": {name: evaluate(classifier, rows, segment_aware=True) for name, rows in domains.items()},
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        mode: {
            domain: {"sample_count": values["sample_count"], "accuracy": values["accuracy"], "macro_f1": values["macro_f1"]}
            for domain, values in domains_result.items()
        }
        for mode, domains_result in result.items()
        if mode in {"whole_text", "segment_aware"}
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
