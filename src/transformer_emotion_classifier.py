from __future__ import annotations

import json
import re
from pathlib import Path

from .emotion_classifier import EMOTION_LABELS, EMOTION_ZH
from .device_utils import resolve_device


class TransformerEmotionClassifier:
    """Lazy Hugging Face emotion classifier with the same interface as EmotionClassifier."""

    def __init__(self, model_dir: str | Path = "models/emotion_transformer", device: str | None = None):
        self.model_dir = Path(model_dir)
        self.requested_device = device
        self.tokenizer = None
        self.model = None
        self.torch = None
        self.device = "cpu"
        self.labels = EMOTION_LABELS
        self.metrics = {}
        self.load_error = ""
        self._load()

    @property
    def available(self) -> bool:
        return self.tokenizer is not None and self.model is not None

    def _load(self) -> None:
        metrics_path = self.model_dir / "metrics.json"
        if metrics_path.exists():
            self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if not (self.model_dir / "config.json").exists():
            self.load_error = f"未找到Transformer模型：{self.model_dir}"
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.torch = torch
            self.device = resolve_device(torch, self.requested_device or "auto", allow_cpu=True)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(self.device)
            self.model.eval()
            id2label = getattr(self.model.config, "id2label", {})
            if id2label:
                self.labels = [id2label[index] for index in sorted(id2label)]
        except Exception as exc:  # pragma: no cover - optional dependency/runtime path
            self.load_error = str(exc)
            self.tokenizer = None
            self.model = None

    def _predict_once(self, text: str) -> dict:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=192)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.no_grad():
            logits = self.model(**inputs).logits[0]
            probabilities = self.torch.softmax(logits, dim=-1).detach().cpu().tolist()
        scores = {label: round(float(prob), 4) for label, prob in zip(self.labels, probabilities)}
        label = max(scores, key=scores.get)
        return {
            "label": label,
            "label_zh": EMOTION_ZH.get(label, label),
            "confidence": scores[label],
            "scores": scores,
            "source": f"SMP2020-EWECT Transformer ({self.model_dir.name})",
        }

    def predict(self, text: str, segment_aware: bool = False) -> dict:
        text = str(text or "").strip()
        if not self.available:
            raise RuntimeError(self.load_error or "Transformer情绪模型不可用")
        if not text:
            return {
                "label": "neutral",
                "label_zh": EMOTION_ZH["neutral"],
                "confidence": 1.0,
                "scores": {"neutral": 1.0},
                "source": f"SMP2020-EWECT Transformer ({self.model_dir.name})",
                "evidence_segment": "",
            }
        segments = [text]
        if segment_aware:
            segments.extend(
                part.strip() for part in re.split(r"[。！？!?；;\n]+", text)
                if len(part.strip()) >= 5
            )
        candidates = [self._predict_once(segment) for segment in segments[:9]]
        expressive = [item for item in candidates if item["label"] != "neutral" and item["confidence"] >= 0.3]
        strongest = max(expressive or candidates, key=lambda item: item["confidence"])
        strongest["evidence_segment"] = segments[candidates.index(strongest)][:120]
        return strongest

    def predict_batch(self, texts: list[str]) -> list[dict]:
        return [self.predict(text) for text in texts]
