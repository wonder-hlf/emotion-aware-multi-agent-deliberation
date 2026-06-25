from __future__ import annotations

from collections import defaultdict

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:  # pragma: no cover
    TfidfVectorizer = None
    cosine_similarity = None

from .debate_agent import states_to_text
from .persona_builder import persona_to_text
from .text_preprocess import tokenize


def _contains_state(content: str, state_value) -> bool:
    if isinstance(state_value, dict):
        state_value = state_value.get("state", "")
    tokens = [tok for tok in str(state_value).replace("，", " ").replace("。", " ").split() if len(tok) >= 2]
    return any(tok[:4] in content for tok in tokens[:8])


def _similarity(a: str, b: str) -> float:
    if not a.strip() or not b.strip():
        return 0.0
    if TfidfVectorizer is not None and cosine_similarity is not None:
        vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None)
        try:
            matrix = vectorizer.fit_transform([a, b])
            return float(cosine_similarity(matrix[0], matrix[1])[0][0])
        except ValueError:
            return 0.0
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return len(ta & tb) / max(1, len(ta | tb))


def _score_from_similarity(value: float, floor: float = 5.0) -> float:
    return round(min(10.0, floor + value * 8), 2)


def evaluate_debate(debate_result: dict, analysis: dict) -> dict:
    per_agent = defaultdict(lambda: {
        "argument": [],
        "source": [],
        "language": [],
        "clash": [],
        "persona_consistency": [],
        "state_consistency": [],
        "emotion_consistency": [],
        "emotion_stability": [],
    })
    clash_agents = {edge["source"] for edge in analysis.get("clashes", [])}
    agent_persona = {agent["role_name"]: agent.get("persona", {}) for agent in debate_result.get("agents", [])}
    trajectories = debate_result.get("emotion_trajectories", {})
    emotion_diversity = len(analysis.get("emotion_distribution", {}))

    for arg in analysis["arguments"]:
        content = arg["content"]
        agent = arg["agent"]
        per_agent[agent]["argument"].append(8 if arg["claim"] and arg.get("reason") else 5)
        source_scores = {"source-grounded": 9, "topic-related": 6, "experience-or-assertion": 4}
        per_agent[agent]["source"].append(source_scores.get(arg["evidence_type"], 4))
        per_agent[agent]["language"].append(max(3, 9 - len(arg.get("fallacies", [])) * 2))
        per_agent[agent]["clash"].append(8 if agent in clash_agents or arg.get("rebuttal") else 5)

        persona_text = persona_to_text(agent_persona.get(agent, {}))
        per_agent[agent]["persona_consistency"].append(_score_from_similarity(_similarity(content, persona_text), floor=5.2))
        states = arg.get("latent_states", {})
        state_text = states_to_text(states)
        state_sim = _similarity(content, state_text)
        state_hits = sum(1 for value in states.values() if _contains_state(content, value))
        per_agent[agent]["state_consistency"].append(round(min(10, max(4 + state_hits, _score_from_similarity(state_sim, floor=5.0))), 2))
        emotion = arg.get("latent_states", {}).get("emotion", {})
        emotion_text = emotion.get("state", "") if isinstance(emotion, dict) else str(emotion)
        persona_emotion = str(agent_persona.get(agent, {}).get("emotion_style", ""))
        per_agent[agent]["emotion_consistency"].append(_score_from_similarity(_similarity(emotion_text, persona_emotion), floor=5.0))

    for agent, points in trajectories.items():
        labels = [point.get("label") for point in points if point.get("round") != 0]
        transitions = sum(1 for left, right in zip(labels, labels[1:]) if left != right)
        stability = max(4.0, 9.0 - transitions * 1.5)
        per_agent[agent]["emotion_stability"].append(round(stability, 2))

    final = {}
    # Emotion diagnostics are reported separately; stability is not inherently better.
    weights = {
        "argument": 0.25,
        "source": 0.20,
        "language": 0.15,
        "clash": 0.15,
        "persona_consistency": 0.10,
        "state_consistency": 0.15,
    }
    for agent, dims in per_agent.items():
        scores = {dim: round(sum(values) / len(values), 2) if values else 0 for dim, values in dims.items()}
        scores["overall"] = round(sum(scores[dim] * weight for dim, weight in weights.items()), 2)
        scores["emotion_diversity"] = min(10, 4 + emotion_diversity)
        final[agent] = scores
    return final


def verify_final_state(debate_result: dict, analysis: dict, scores: dict, expected_agents: int, expected_rounds: int) -> dict:
    agents = debate_result.get("agents", [])
    speeches = debate_result.get("speeches", [])
    checks = [
        ("加载指定数量的模板Persona Agent", len(agents) >= expected_agents),
        ("每个Agent包含模板Persona", all(bool(agent.get("persona")) for agent in agents)),
        ("每个Agent生成六维Latent States", all(len(agent.get("latent_states", {})) >= 6 for agent in agents)),
        ("每条发言均包含情绪分类结果", all(bool(speech.get("emotion")) for speech in speeches)),
        ("形成每个Agent逐轮情绪轨迹", len(debate_result.get("emotion_trajectories", {})) >= expected_agents),
        ("完成指定轮数讨论", len({s.get("round") for s in speeches if isinstance(s.get("round"), int)}) >= expected_rounds),
        ("每条发言均解析论证结构", len(analysis.get("arguments", [])) == len(speeches)),
        ("完成跨Agent交锋关系分析", "clashes" in analysis),
        ("完成共识和分歧分析", "consensus" in analysis and "conflicts" in analysis),
        ("输出所有Agent多维评分", len(scores) >= expected_agents),
    ]
    passed = sum(1 for _, result in checks if result)
    return {
        "passed": passed,
        "total": len(checks),
        "score": round(passed / len(checks), 4),
        "checks": [{"item": item, "passed": result} for item, result in checks],
    }
