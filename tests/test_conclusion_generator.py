from pathlib import Path

from src.conclusion_generator import generate_conclusion
from src.debate_agent import PersonaDebateAgent
from src.debate_analyzer import analyze_debate
from src.debate_manager import DebateManager
from src.evaluator import evaluate_debate
from src.io_utils import read_json
from src.report_generator import generate_report
import src.conclusion_generator as conclusion_module


ROOT = Path(__file__).resolve().parents[1]


def test_rule_conclusion_is_structured_and_in_report():
    configs = read_json(ROOT / "data" / "demo_agents" / "manual_agents.json")[:4]
    agents = [PersonaDebateAgent.from_config(item) for item in configs]
    result = DebateManager(agents, rounds=2).run(
        "大学生是否应该使用AI辅助学习",
        "AI可以帮助检索资料和梳理思路，但也可能造成过度依赖和学术诚信问题。",
    )
    analysis = analyze_debate(result)
    scores = evaluate_debate(result, analysis)
    conclusion = generate_conclusion(result, analysis)
    report = generate_report(result, analysis, scores, conclusion)

    assert conclusion["method"] == "rule"
    assert len(conclusion["final_summary"]) > 80
    assert conclusion["conditions"]
    assert conclusion["action_items"]
    assert "讨论最终结论" in report
    assert conclusion["headline"] in report


def test_llm_conclusion_falls_back_when_it_invents_participant_count(monkeypatch):
    invented = """
    {
      "headline": "讨论总结",
      "final_summary": "共有9位参与者围绕公共决策展开讨论，并形成了新的伦理共识。",
      "recommended_position": "全面推进",
      "conditions": ["建立规则"],
      "action_items": ["立即实施"],
      "unresolved_questions": ["暂无"],
      "confidence_note": "高置信"
    }
    """
    monkeypatch.setattr(conclusion_module, "llm_inference", lambda *args, **kwargs: invented)
    result = generate_conclusion(
        {"topic": "大学生是否应该使用AI辅助学习", "summary": "AI可提高效率。", "agents": [{}, {}, {}, {}]},
        {
            "stance_distribution": {"谨慎支持": 2},
            "shared_focus": ["学习效率"],
            "consensus": [],
            "conflicts": [],
            "arguments": [],
        },
        use_llm=True,
    )
    assert result["method"] == "rule"
    assert "fallback_reason" in result
