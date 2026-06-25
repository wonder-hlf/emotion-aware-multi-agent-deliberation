from __future__ import annotations

import json
import math
import re
from pathlib import Path

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None


EMOTION_LABELS = ["neutral", "happy", "angry", "sad", "fear", "surprise"]
EMOTION_ZH = {
    "neutral": "无明显情绪",
    "happy": "积极/愉悦",
    "angry": "愤怒/不满",
    "sad": "悲伤/失落",
    "fear": "恐惧/担忧",
    "surprise": "惊奇/意外",
}

EMOTION_CUES = {
    "happy": ["开心", "高兴", "支持", "感谢", "希望", "很好", "赞", "加油", "幸福"],
    "angry": ["气", "愤怒", "离谱", "无语", "反对", "荒唐", "烦", "必须", "责任"],
    "sad": ["难过", "悲伤", "失望", "遗憾", "痛苦", "无奈", "心酸"],
    "fear": ["害怕", "恐惧", "担心", "风险", "危险", "焦虑", "后果"],
    "surprise": ["惊讶", "居然", "竟然", "没想到", "意外", "真的吗"],
}


def _softmax(values: list[float]) -> list[float]:
    if not values:
        return []
    peak = max(values)
    exp = [math.exp(value - peak) for value in values]
    total = sum(exp) or 1.0
    return [value / total for value in exp]


class EmotionClassifier:
    def __init__(self, model_dir: str | Path = "models/emotion_classifier"):
        self.model_dir = Path(model_dir)
        self.vectorizer = None
        self.model = None
        self.labels = EMOTION_LABELS
        self.metrics = {}
        self.selected_model = "linear_svc"
        self._load()

    @property
    def available(self) -> bool:
        return self.vectorizer is not None and self.model is not None

    def _load(self) -> None:
        if joblib is None:
            return
        vectorizer_path = self.model_dir / "vectorizer.pkl"
        if not vectorizer_path.exists():
            vectorizer_path = self.model_dir / "tfidf_vectorizer.pkl"
        model_path = self.model_dir / "classifier.pkl"
        if not model_path.exists():
            model_path = self.model_dir / "linear_svc.pkl"
        if vectorizer_path.exists() and model_path.exists():
            self.vectorizer = joblib.load(vectorizer_path)
            self.model = joblib.load(model_path)
        label_path = self.model_dir / "label2id.json"
        if label_path.exists():
            mapping = json.loads(label_path.read_text(encoding="utf-8"))
            self.labels = [label for label, _ in sorted(mapping.items(), key=lambda item: item[1])]
        metrics_path = self.model_dir / "metrics.json"
        if metrics_path.exists():
            self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.selected_model = self.metrics.get("selected_model", "linear_svc")

    def predict(self, text: str, segment_aware: bool = False) -> dict:
        text = str(text or "").strip()
        if self.available and text:
            if not segment_aware:
                result = self._predict_model_once(text)
                result["evidence_segment"] = text[:120]
                return result
            segments = [text] + [
                part.strip() for part in re.split(r"[。！？!?；;\n]+", text)
                if len(part.strip()) >= 5
            ][:8]
            candidates = [self._predict_model_once(segment) for segment in segments]
            expressive = [item for item in candidates if item["label"] != "neutral" and item["confidence"] >= 0.3]
            strongest = max(expressive or candidates, key=lambda item: item["confidence"])
            strongest["evidence_segment"] = segments[candidates.index(strongest)][:120]
            return strongest
        return self._heuristic_predict(text)

    def predict_batch(self, texts: list[str]) -> list[dict]:
        return [self.predict(text) for text in texts]

    def _predict_model_once(self, text: str) -> dict:
        features = self.vectorizer.transform([text])
        label = str(self.model.predict(features)[0])
        classes = [str(item) for item in self.model.classes_]
        probabilities = None
        if hasattr(self.model, "predict_proba"):
            try:
                probabilities = self.model.predict_proba(features)[0].tolist()
            except (AttributeError, TypeError, ValueError):
                probabilities = None
        if probabilities is None:
            scores = self.model.decision_function(features)
            raw_scores = scores[0].tolist() if getattr(scores, "ndim", 1) > 1 else scores.tolist()
            probabilities = _softmax(raw_scores)
        score_map = {name: round(prob, 4) for name, prob in zip(classes, probabilities)}
        confidence = max(score_map.values()) if score_map else 0.0
        return {
            "label": label,
            "label_zh": EMOTION_ZH.get(label, label),
            "confidence": round(confidence, 4),
            "scores": score_map,
            "source": f"SMP2020-EWECT {self._model_display_name()}",
        }

    def _model_display_name(self) -> str:
        return {
            "linear_svc": "LinearSVC",
            "logistic_regression": "LogisticRegression",
            "multinomial_nb": "MultinomialNB",
        }.get(self.selected_model, self.selected_model)

    def _heuristic_predict(self, text: str) -> dict:
        scores = {label: 0 for label in EMOTION_LABELS}
        for label, cues in EMOTION_CUES.items():
            scores[label] = sum(1 for cue in cues if cue in text)
        label, hits = max(scores.items(), key=lambda item: item[1])
        if hits == 0:
            label = "neutral"
        confidence = 0.65 if hits >= 2 else (0.52 if hits == 1 else 0.45)
        return {
            "label": label,
            "label_zh": EMOTION_ZH[label],
            "confidence": confidence,
            "scores": scores,
            "source": "关键词规则兜底",
        }


_DEFAULT_CLASSIFIER: EmotionClassifier | None = None


def get_default_emotion_classifier() -> EmotionClassifier:
    global _DEFAULT_CLASSIFIER
    if _DEFAULT_CLASSIFIER is None:
        _DEFAULT_CLASSIFIER = EmotionClassifier()
    return _DEFAULT_CLASSIFIER


def predict_emotion(text: str) -> dict:
    return get_default_emotion_classifier().predict(text)
