from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.smp_preprocess import clean_weibo_text


LABELS = ["neutral", "happy", "angry", "sad", "fear", "surprise"]


def normalized_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def read_smp_json(path: str | Path, clean: bool = True) -> list[dict]:
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    result = []
    for row in rows:
        label = str(row.get("label", "")).strip()
        raw_text = str(row.get("content", ""))
        text = clean_weibo_text(raw_text) if clean else raw_text.strip()
        if text and label in LABELS:
            result.append({
                "id": str(row.get("id", "")),
                "text": text,
                "label": label,
                "source_file": path.name,
            })
    return result


def load_many(paths: list[str], clean: bool = True) -> list[dict]:
    rows = []
    for path in paths:
        rows.extend(read_smp_json(path, clean=clean))
    return rows


def deduplicate_rows(rows: list[dict]) -> tuple[list[dict], dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[normalized_text(row["text"])].append(row)

    kept = []
    conflicting_groups = 0
    for items in grouped.values():
        label_counts = Counter(item["label"] for item in items)
        top = label_counts.most_common()
        if len(top) > 1 and top[0][1] == top[1][1]:
            conflicting_groups += 1
            continue
        kept.append({**items[0], "label": top[0][0]})
    return kept, {
        "input_rows": len(rows),
        "output_rows": len(kept),
        "removed_rows": len(rows) - len(kept),
        "conflicting_tie_groups_removed": conflicting_groups,
    }


def exclude_text_overlap(rows: list[dict], reference_rows: list[dict]) -> tuple[list[dict], dict]:
    reference = {normalized_text(row["text"]) for row in reference_rows}
    kept = [row for row in rows if normalized_text(row["text"]) not in reference]
    return kept, {
        "input_rows": len(rows),
        "output_rows": len(kept),
        "overlap_rows_removed": len(rows) - len(kept),
    }


def evaluate_model(name: str, model, vectorizer, rows: list[dict]) -> dict:
    x_eval = vectorizer.transform([row["text"] for row in rows])
    y_true = [row["label"] for row in rows]
    y_pred = model.predict(x_eval)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    return {
        "model": name,
        "sample_count": len(rows),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(macro_precision), 4),
        "macro_recall": round(float(macro_recall), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)), 4),
        "classification_report": classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def train_and_compare(
    train_rows: list[dict],
    valid_rows: list[dict],
    output_dir: str | Path,
    evaluation_sets: dict[str, list[dict]] | None = None,
    preprocessing: dict | None = None,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    texts = [row["text"] for row in train_rows]
    labels = [row["label"] for row in train_rows]
    results = {}

    count_vectorizer = CountVectorizer(analyzer="char", ngram_range=(2, 3), min_df=2, max_features=120000)
    x_count = count_vectorizer.fit_transform(texts)
    nb = MultinomialNB(alpha=1.0).fit(x_count, labels)
    results["multinomial_nb"] = evaluate_model("CountVectorizer + MultinomialNB", nb, count_vectorizer, valid_rows)

    tfidf_logistic = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, max_features=180000, sublinear_tf=True)
    x_tfidf_logistic = tfidf_logistic.fit_transform(texts)
    logistic = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced").fit(x_tfidf_logistic, labels)
    results["logistic_regression"] = evaluate_model("Char TF-IDF + LogisticRegression", logistic, tfidf_logistic, valid_rows)

    tfidf_svc = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, max_features=220000, sublinear_tf=True)
    x_tfidf_svc = tfidf_svc.fit_transform(texts)
    svc = LinearSVC(C=1.0, class_weight="balanced").fit(x_tfidf_svc, labels)
    results["linear_svc"] = evaluate_model("Char TF-IDF + LinearSVC", svc, tfidf_svc, valid_rows)

    candidates = {
        "multinomial_nb": (nb, count_vectorizer),
        "logistic_regression": (logistic, tfidf_logistic),
        "linear_svc": (svc, tfidf_svc),
    }
    selected_key = max(results, key=lambda key: results[key]["macro_f1"])
    selected_model, selected_vectorizer = candidates[selected_key]
    label2id = {label: idx for idx, label in enumerate(LABELS)}
    joblib.dump(selected_vectorizer, output_dir / "vectorizer.pkl")
    joblib.dump(selected_model, output_dir / "classifier.pkl")
    joblib.dump(tfidf_svc, output_dir / "tfidf_vectorizer.pkl")
    joblib.dump(svc, output_dir / "linear_svc.pkl")
    joblib.dump(logistic, output_dir / "logistic_regression.pkl")
    (output_dir / "label2id.json").write_text(json.dumps(label2id, ensure_ascii=False, indent=2), encoding="utf-8")

    selected_evaluation = {
        split: evaluate_model(results[selected_key]["model"], selected_model, selected_vectorizer, rows)
        for split, rows in (evaluation_sets or {}).items()
        if rows
    }
    metrics = {
        "dataset": "SMP2020-EWECT",
        "sklearn_version": sklearn.__version__,
        "train_size": len(train_rows),
        "validation_size": len(valid_rows),
        "label_distribution": dict(Counter(labels)),
        "preprocessing": preprocessing or {},
        "models": results,
        "selected_model": selected_key,
        "selected_model_evaluation": selected_evaluation,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="训练并严格评估SMP2020-EWECT微博六分类情绪模型")
    parser.add_argument("--train", nargs="+", default=["评测数据集/train/usual_train.txt", "评测数据集/train/virus_train.txt"])
    parser.add_argument("--valid", nargs="+", default=["评测数据集/eval（刷榜数据集）/usual_eval_labeled.txt", "评测数据集/eval（刷榜数据集）/virus_eval_labeled.txt"])
    parser.add_argument("--test", nargs="+", default=["评测数据集/test（最终评测集）/真实评测集/usual_test_labeled.txt", "评测数据集/test（最终评测集）/真实评测集/virus_test_labeled.txt"])
    parser.add_argument("--output-dir", default="models/emotion_classifier")
    parser.add_argument("--no-clean", action="store_true", help="不执行微博文本清洗，仅用于复现实验")
    parser.add_argument("--keep-duplicates", action="store_true", help="保留各split内部重复文本")
    parser.add_argument("--keep-eval-overlap", action="store_true", help="保留与训练集重复的验证/测试文本")
    args = parser.parse_args()

    clean = not args.no_clean
    raw_train = load_many(args.train, clean=clean)
    raw_valid = load_many(args.valid, clean=clean)
    raw_test = load_many(args.test, clean=clean)

    if args.keep_duplicates:
        train_rows, valid_rows, test_rows = raw_train, raw_valid, raw_test
        dedup_stats = {}
    else:
        train_rows, train_dedup = deduplicate_rows(raw_train)
        valid_rows, valid_dedup = deduplicate_rows(raw_valid)
        test_rows, test_dedup = deduplicate_rows(raw_test)
        dedup_stats = {"train": train_dedup, "valid": valid_dedup, "test": test_dedup}

    valid_full = valid_rows
    test_full = test_rows
    overlap_stats = {}
    if not args.keep_eval_overlap:
        valid_rows, overlap_stats["valid_vs_train"] = exclude_text_overlap(valid_rows, train_rows)
        test_rows, overlap_stats["test_vs_train"] = exclude_text_overlap(test_rows, train_rows)

    preprocessing = {
        "clean_weibo_text": clean,
        "deduplicate_within_split": not args.keep_duplicates,
        "exclude_train_overlap_from_primary_eval": not args.keep_eval_overlap,
        "deduplication": dedup_stats,
        "overlap": overlap_stats,
    }
    metrics = train_and_compare(
        train_rows,
        valid_rows,
        args.output_dir,
        evaluation_sets={
            "validation_primary": valid_rows,
            "validation_full": valid_full,
            "test_primary": test_rows,
            "test_full": test_full,
        },
        preprocessing=preprocessing,
    )
    print(json.dumps({
        "train_size": metrics["train_size"],
        "validation_size": metrics["validation_size"],
        "selected_model": metrics["selected_model"],
        "validation_results": {
            name: {"accuracy": value["accuracy"], "macro_f1": value["macro_f1"]}
            for name, value in metrics["models"].items()
        },
        "selected_model_evaluation": {
            name: {"sample_count": value["sample_count"], "accuracy": value["accuracy"], "macro_f1": value["macro_f1"]}
            for name, value in metrics["selected_model_evaluation"].items()
        },
        "saved_to": args.output_dir,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
