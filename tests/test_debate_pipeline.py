from pathlib import Path

from src.debate_agent import PersonaDebateAgent
from src.debate_analyzer import analyze_debate
from src.debate_manager import DebateManager
from src.conclusion_generator import generate_conclusion
from src.evaluator import evaluate_debate, verify_final_state
from src.io_utils import read_json
from src.report_generator import generate_report


ROOT = Path(__file__).resolve().parents[1]


def test_debate_pipeline_smoke():
    configs = read_json(ROOT / "data" / "demo_agents" / "manual_agents.json")[:4]
    agents = [PersonaDebateAgent.from_config(item) for item in configs]
    manager = DebateManager(agents, rounds=2)
    result = manager.run(
        "大学生是否应该使用AI辅助学习",
        "AI可以帮助检索资料和梳理思路，但也可能造成过度依赖和学术诚信问题。",
    )
    analysis = analyze_debate(result)
    scores = evaluate_debate(result, analysis)
    verification = verify_final_state(result, analysis, scores, expected_agents=4, expected_rounds=2)
    conclusion = generate_conclusion(result, analysis)
    report = generate_report(result, analysis, scores, conclusion)

    assert len(result["speeches"]) == 8
    assert len({speech["content"] for speech in result["speeches"]}) == 8
    assert all("generation_source" in speech for speech in result["speeches"])
    assert all("max_previous_similarity" in speech for speech in result["speeches"])
    assert all(len(agent.get("latent_states", {})) >= 6 for agent in result["agents"])
    assert all(speech.get("emotion", {}).get("label") for speech in result["speeches"])
    assert all(speech.get("emotion_prediction", {}).get("label") for speech in result["speeches"])
    assert len(result["emotion_trajectories"]) == 4
    assert len(analysis["arguments"]) == 8
    assert analysis["emotion_distribution"]
    assert analysis["emotion_by_agent"]
    assert analysis["emotion_by_round"]
    assert verification["passed"] >= 7
    assert conclusion["final_summary"]
    assert len(report) > 500
