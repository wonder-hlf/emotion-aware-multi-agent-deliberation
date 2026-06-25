from pathlib import Path

from src.experiment_runner import run_emotion_ablation
from src.io_utils import read_json


ROOT = Path(__file__).resolve().parents[1]


def test_emotion_ablation_regenerates_discussion_text():
    configs = read_json(ROOT / "data" / "demo_agents" / "manual_agents.json")[:2]
    result = run_emotion_ablation(configs, "AI辅助学习", "AI可能提高效率，也可能带来风险。", rounds=2)
    with_emotion = result["with_smp2020_emotion"]
    without_emotion = result["without_emotion_classifier"]
    assert with_emotion["sample_speeches"] != without_emotion["sample_speeches"]
    assert with_emotion["emotion_diversity"] >= without_emotion["emotion_diversity"]
    assert with_emotion["generation_metrics"]["speech_count"] == 4
