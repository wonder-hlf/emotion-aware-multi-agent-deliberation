from __future__ import annotations

import argparse
import json

from .io_utils import read_jsonl, write_jsonl
from .llm_client import llm_inference
from .persona_builder import extract_json_object, persona_to_text
from .stance_analyzer import classify_stance


STATE_KEYS = ["belief", "goal", "value", "stance", "emotion", "communication"]


def state_prompt(persona: dict | str, context: str, response: str, related_history: list[str] | None = None) -> list[dict]:
    history_text = "\n".join(f"- {item}" for item in (related_history or [])) or "无"
    return [
        {"role": "system", "content": "你是一个用户潜在状态标注器。请输出严格JSON。"},
        {
            "role": "user",
            "content": (
                "请根据用户长期画像、当前上下文和真实回复，抽取该用户在当前上下文下的六类潜在状态。\n\n"
                f"【用户长期画像】\n{persona_to_text(persona)}\n\n"
                f"【相关历史】\n{history_text}\n\n"
                f"【当前上下文】\n{context}\n\n"
                f"【该用户真实回复】\n{response}\n\n"
                "请输出严格 JSON，包含 belief、goal、value、stance、emotion、communication。"
                "每个字段包含 state、evidence、confidence。confidence 为0到1。"
            ),
        },
    ]


def topic_state_prompt(persona: dict | str, topic: str, summary: str, related_history: list[str] | None = None) -> list[dict]:
    history_text = "\n".join(f"- {item}" for item in (related_history or [])) or "无相关历史"
    return [
        {
            "role": "system",
            "content": "你是新议题下的用户状态建模器。只能根据匿名用户画像、议题资料和相关历史推断状态，不得假设用户已经说过某段回复。输出严格JSON。",
        },
        {
            "role": "user",
            "content": (
                f"【用户长期画像】\n{persona_to_text(persona)}\n\n"
                f"【新议题】\n{topic}\n\n"
                f"【资料摘要】\n{summary}\n\n"
                f"【相关历史发言】\n{history_text}\n\n"
                "请推断该用户在新议题下最可能具有的 belief、goal、value、stance、emotion、communication。"
                "每个字段必须包含 state、evidence、confidence；evidence 应引用画像、摘要或相关历史，证据不足时降低 confidence。"
            ),
        },
    ]


def heuristic_state(persona: dict | str, context: str, response: str) -> dict:
    persona_text = persona_to_text(persona)
    text = f"{context}\n{response}"

    def confidence(cues: list[str]) -> float:
        return round(min(0.95, 0.35 + 0.12 * sum(1 for cue in cues if cue in text)), 2)

    stance_label = classify_stance(response, fallback="条件/中立")
    stance = {
        "支持": "倾向支持当前议题",
        "谨慎支持": "倾向条件支持当前议题",
        "反对": "倾向反对当前议题",
        "条件/中立": "倾向中立或条件判断",
    }.get(stance_label, "倾向中立或条件判断")

    emotion = "理性克制"
    if any(word in response for word in ["离谱", "烦", "气", "无语", "笑死"]):
        emotion = "带有明显不满或吐槽"
    elif any(word in response for word in ["担心", "风险", "害怕"]):
        emotion = "理性但带有担忧"

    communication = "结合个人表达习惯进行自然回复"
    if "反问" in persona_text or any(mark in response for mark in ["？", "?"]):
        communication = "倾向使用反问和追问推进观点"
    elif "因果" in persona_text or any(word in response for word in ["因为", "所以"]):
        communication = "倾向使用因果链条解释观点"

    return {
        "belief": {"state": "用户认为该议题需要结合现实条件判断，不能只看表面态度。", "evidence": response[:80], "confidence": confidence(["现实", "具体", "情况", "执行"])},
        "goal": {"state": "表达对当前议题的个人判断，并影响他人关注其重视的角度。", "evidence": response[:80], "confidence": 0.66},
        "value": {"state": f"延续persona中的价值倾向：{persona_text[:80]}", "evidence": "来自长期画像与当前回复", "confidence": 0.68},
        "stance": {"state": stance, "evidence": response[:80], "confidence": confidence(["支持", "赞成", "反对", "不能", "应该"])},
        "emotion": {"state": emotion, "evidence": response[:80], "confidence": confidence(["担心", "风险", "离谱", "无语", "烦"])},
        "communication": {"state": communication, "evidence": response[:80], "confidence": 0.7},
    }


def heuristic_topic_state(
    persona: dict | str,
    topic: str,
    summary: str,
    related_history: list[str] | None = None,
    source_emotion: dict | None = None,
) -> dict:
    persona_text = persona_to_text(persona)
    history_text = " ".join(related_history or [])
    evidence = (history_text[:100] or persona_text[:100] or summary[:100]).strip()
    combined = f"{persona_text} {history_text}"

    stance = "倾向结合条件审慎判断"
    if any(word in combined for word in ["风险", "谨慎", "责任", "边界", "担忧"]):
        stance = "倾向谨慎或强调风险边界"
    elif any(word in combined for word in ["效率", "实践", "可行", "便利", "创新"]):
        stance = "倾向条件支持并关注实际效果"
    elif any(word in combined for word in ["反对", "批判", "质疑", "一刀切"]):
        stance = "倾向质疑简单结论并要求具体分析"

    values = persona.get("values", []) if isinstance(persona, dict) else []
    value_state = "、".join(values[:3]) if values else "现实可行性、公共影响与个体选择"
    communication = persona.get("communication_style", "自然、克制地表达观点") if isinstance(persona, dict) else "自然、克制地表达观点"
    emotion = persona.get("emotion_style", "理性克制") if isinstance(persona, dict) else "理性克制"
    confidence = 0.72 if related_history else 0.58
    return {
        "belief": {"state": f"用户认为“{topic}”需要结合资料中的现实影响和具体执行条件判断。", "evidence": summary[:100], "confidence": confidence},
        "goal": {"state": "提出符合自身长期价值倾向的判断，并回应其他观点可能忽略的问题。", "evidence": evidence, "confidence": confidence},
        "value": {"state": value_state, "evidence": persona_text[:100], "confidence": confidence},
        "stance": {"state": stance, "evidence": evidence, "confidence": confidence},
        "emotion": {
            "state": emotion,
            "evidence": persona_text[:100],
            "confidence": max(0.5, confidence - 0.05),
            "source_context": source_emotion or {},
        },
        "communication": {"state": communication, "evidence": persona_text[:100], "confidence": confidence},
    }


def generate_topic_states(
    persona: dict | str,
    topic: str,
    summary: str,
    related_history: list[str] | None = None,
    use_llm: bool = False,
    provider: str = "deepseek",
    model: str = "deepseek-chat",
    source_emotion: dict | None = None,
) -> dict:
    """Infer topic-specific states without relying on a generated pseudo response."""
    if use_llm:
        try:
            raw = llm_inference(
                topic_state_prompt(persona, topic, summary, related_history),
                provider=provider,
                model=model,
                temperature=0.1,
                max_tokens=1000,
            )
            state = extract_json_object(raw)
            if all(key in state for key in STATE_KEYS):
                if source_emotion and isinstance(state.get("emotion"), dict):
                    state["emotion"]["source_context"] = source_emotion
                return state
        except Exception:
            pass
    return heuristic_topic_state(persona, topic, summary, related_history, source_emotion)


def extract_latent_states(
    persona: dict | str,
    context: str,
    response: str,
    related_history: list[str] | None = None,
    use_llm: bool = False,
    provider: str = "deepseek",
    model: str = "deepseek-chat",
) -> dict:
    if use_llm:
        try:
            raw = llm_inference(state_prompt(persona, context, response, related_history), provider=provider, model=model, temperature=0.1, max_tokens=1000)
            state = extract_json_object(raw)
            if all(key in state for key in STATE_KEYS):
                return state
        except Exception:
            pass
    return heuristic_state(persona, context, response)


def main() -> None:
    parser = argparse.ArgumentParser(description="为context-response样本抽取latent states")
    parser.add_argument("--pairs", default="data/processed/train_pairs.jsonl")
    parser.add_argument("--persona", default="data/processed/persona.jsonl")
    parser.add_argument("--output", default="data/processed/latent_states.jsonl")
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--provider", default="deepseek")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    personas = {row["user_id"]: row["persona"] for row in read_jsonl(args.persona)}
    pairs = read_jsonl(args.pairs)
    if args.limit:
        pairs = pairs[: args.limit]
    rows = []
    for pair in pairs:
        persona = personas.get(pair["user_id"], {})
        states = extract_latent_states(persona, pair["context"], pair["response"], use_llm=args.use_llm, provider=args.provider, model=args.model)
        rows.append({**pair, "persona": persona, "latent_states": states})
    write_jsonl(args.output, rows)
    print(f"latent states标注完成：{len(rows)}")


if __name__ == "__main__":
    main()
