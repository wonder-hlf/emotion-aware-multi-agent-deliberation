from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.train_emotion_classifier import (
    LABELS,
    deduplicate_rows,
    exclude_text_overlap,
    load_many,
)
from src.device_utils import bf16_supported, device_name, resolve_device


def _prepare_splits(args) -> tuple[list[dict], list[dict], list[dict], dict]:
    train_rows, train_dedup = deduplicate_rows(load_many(args.train))
    valid_full, valid_dedup = deduplicate_rows(load_many(args.valid))
    test_full, test_dedup = deduplicate_rows(load_many(args.test))
    valid_rows, valid_overlap = exclude_text_overlap(valid_full, train_rows)
    test_rows, test_overlap = exclude_text_overlap(test_full, train_rows)
    preprocessing = {
        "clean_weibo_text": True,
        "deduplicate_within_split": True,
        "exclude_train_overlap_from_primary_eval": True,
        "deduplication": {"train": train_dedup, "valid": valid_dedup, "test": test_dedup},
        "overlap": {"valid_vs_train": valid_overlap, "test_vs_train": test_overlap},
    }
    return train_rows, valid_rows, test_rows, preprocessing


def main() -> None:
    parser = argparse.ArgumentParser(description="微调中文Transformer完成SMP2020-EWECT六分类情绪识别")
    parser.add_argument("--train", nargs="+", default=["评测数据集/train/usual_train.txt", "评测数据集/train/virus_train.txt"])
    parser.add_argument("--valid", nargs="+", default=["评测数据集/eval（刷榜数据集）/usual_eval_labeled.txt", "评测数据集/eval（刷榜数据集）/virus_eval_labeled.txt"])
    parser.add_argument("--test", nargs="+", default=["评测数据集/test（最终评测集）/真实评测集/usual_test_labeled.txt", "评测数据集/test（最终评测集）/真实评测集/virus_test_labeled.txt"])
    parser.add_argument("--model-name", default="hfl/chinese-macbert-large")
    parser.add_argument("--output-dir", default="models/emotion_transformer")
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1.5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--class-weight-power", type=float, default=0.5, help="类别权重使用 count^-power，0表示不加权")
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "xpu", "cpu"], default="auto")
    parser.add_argument("--hf-endpoint", default=os.getenv("HF_ENDPOINT", ""))
    parser.add_argument("--optim", default="adamw_torch")
    parser.add_argument("--fp16", action="store_true", help="强制使用FP16；默认在CUDA上自动选择BF16或FP16")
    parser.add_argument("--bf16", action="store_true", help="强制使用BF16")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--no-auto-resume", action="store_true", help="忽略已有checkpoint并从头训练")
    parser.add_argument("--allow-cpu", action="store_true", help="允许在CPU上训练，仅用于调试，不建议用于完整训练")
    args = parser.parse_args()

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    try:
        import numpy as np
        import torch
        from datasets import Dataset
        from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            EarlyStoppingCallback,
            Trainer,
            TrainingArguments,
        )
        from transformers.trainer_utils import get_last_checkpoint
    except ImportError as exc:
        raise SystemExit("请先安装Transformer训练依赖：pip install -r requirements-transformer.txt") from exc

    train_rows, valid_rows, test_rows, preprocessing = _prepare_splits(args)
    try:
        selected_device = resolve_device(torch, args.device, allow_cpu=args.allow_cpu)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    os.environ["ACCELERATE_TORCH_DEVICE"] = selected_device
    print(f"训练设备：{selected_device} / {device_name(torch, selected_device)}")
    label2id = {label: index for index, label in enumerate(LABELS)}
    id2label = {index: label for label, index in label2id.items()}
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def to_dataset(rows: list[dict]):
        dataset = Dataset.from_dict({
            "text": [row["text"] for row in rows],
            "labels": [label2id[row["label"]] for row in rows],
        })
        return dataset.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=args.max_length),
            batched=True,
            remove_columns=["text"],
        )

    train_dataset = to_dataset(train_rows)
    valid_dataset = to_dataset(valid_rows)
    test_dataset = to_dataset(test_rows)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        label2id=label2id,
        id2label=id2label,
    )
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if trainable_parameters != total_parameters:
        raise RuntimeError(
            "检测到冻结参数，当前配置不是全参数微调："
            f"{trainable_parameters:,}/{total_parameters:,}"
        )
    print(
        "全参数微调确认："
        f"{trainable_parameters:,}/{total_parameters:,} 参数参与训练（100%）"
    )
    use_gradient_checkpointing = not args.no_gradient_checkpointing
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            labels, predictions, labels=list(range(len(LABELS))), average="macro", zero_division=0
        )
        return {
            "accuracy": accuracy_score(labels, predictions),
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "weighted_f1": f1_score(labels, predictions, average="weighted", zero_division=0),
        }

    output_dir = Path(args.output_dir)
    device_bf16_supported = bf16_supported(torch, selected_device)
    use_bf16 = selected_device in {"cuda", "xpu"} and (
        args.bf16 or (device_bf16_supported and not args.fp16)
    )
    # Transformers的FP16 Trainer路径主要针对CUDA；XPU优先使用BF16或FP32。
    use_fp16 = selected_device == "cuda" and not use_bf16

    label_counts = Counter(row["label"] for row in train_rows)
    class_weights = torch.tensor(
        [(len(train_rows) / max(1, label_counts[label])) ** args.class_weight_power for label in LABELS],
        dtype=torch.float,
    )
    class_weights = class_weights / class_weights.mean()

    class StrongEmotionTrainer(Trainer):
        def __init__(self, *trainer_args, **trainer_kwargs):
            super().__init__(*trainer_args, **trainer_kwargs)
            # 自定义loss按每个micro-batch求均值，不消费num_items_in_batch。
            # 告知Trainer在梯度累积时执行正确的loss缩放。
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss_function = torch.nn.CrossEntropyLoss(
                weight=class_weights.to(outputs.logits.device),
                label_smoothing=args.label_smoothing,
            )
            loss = loss_function(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

    updates_per_epoch = math.ceil(
        math.ceil(len(train_dataset) / args.batch_size) / args.gradient_accumulation_steps
    )
    warmup_steps = math.ceil(updates_per_epoch * args.epochs * args.warmup_ratio)
    if selected_device == "xpu":
        print("提示：Intel XPU 首个训练 step 可能因算子初始化等待数分钟，之后会持续显示训练进度。")

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size or args.batch_size * 2,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=warmup_steps,
        lr_scheduler_type=args.lr_scheduler_type,
        max_grad_norm=1.0,
        optim=args.optim,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=use_fp16,
        bf16=use_bf16,
        gradient_checkpointing=use_gradient_checkpointing,
        use_cpu=selected_device == "cpu",
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = StrongEmotionTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    checkpoint_dir = output_dir / "checkpoints"
    resume_checkpoint = None if args.no_auto_resume else get_last_checkpoint(str(checkpoint_dir))
    if resume_checkpoint:
        print(f"检测到已有训练进度，将自动恢复：{resume_checkpoint}")
    else:
        print("未检测到可恢复checkpoint，将从头开始训练。")
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    validation_metrics = trainer.evaluate(valid_dataset, metric_key_prefix="validation")
    test_metrics = trainer.evaluate(test_dataset, metric_key_prefix="test")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    metrics = {
        "dataset": "SMP2020-EWECT",
        "model_name": args.model_name,
        "model_type": "transformer_sequence_classification",
        "fine_tuning_method": "full_parameter",
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "trainable_parameter_ratio": round(trainable_parameters / total_parameters, 6),
        "resumed_from_checkpoint": resume_checkpoint,
        "train_size": len(train_rows),
        "validation_size": len(valid_rows),
        "test_size": len(test_rows),
        "label_distribution": dict(Counter(row["label"] for row in train_rows)),
        "class_weights": {label: round(float(weight), 4) for label, weight in zip(LABELS, class_weights)},
        "precision": "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32"),
        "device": selected_device,
        "device_name": device_name(torch, selected_device),
        "gradient_checkpointing": use_gradient_checkpointing,
        "preprocessing": preprocessing,
        "training": vars(args),
        "validation": {key: round(float(value), 4) for key, value in validation_metrics.items() if isinstance(value, (int, float))},
        "test": {key: round(float(value), 4) for key, value in test_metrics.items() if isinstance(value, (int, float))},
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
