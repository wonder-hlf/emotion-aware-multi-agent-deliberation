from pathlib import Path

from src.emotion_classifier import EMOTION_LABELS, EmotionClassifier


ROOT = Path(__file__).resolve().parents[1]


def test_trained_emotion_classifier_predicts_six_class_output():
    classifier = EmotionClassifier(ROOT / "models" / "emotion_classifier")
    result = classifier.predict("这个规定太离谱了，我真的非常生气。")
    assert classifier.available
    assert result["label"] in EMOTION_LABELS
    assert 0 <= result["confidence"] <= 1
    assert result["source"].startswith("SMP2020-EWECT ")


def test_predict_batch_and_empty_text():
    classifier = EmotionClassifier(ROOT / "models" / "emotion_classifier")
    results = classifier.predict_batch(["太开心了", ""])
    assert len(results) == 2
    assert all(result["label"] in EMOTION_LABELS for result in results)
