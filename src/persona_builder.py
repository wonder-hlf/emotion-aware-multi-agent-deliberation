from __future__ import annotations

import argparse
import json
from collections import Counter

from .io_utils import read_jsonl, write_jsonl
from .llm_client import llm_inference
from .text_preprocess import tokenize


PERSONA_SYSTEM = "你是一个用户画像分析助手。请只根据匿名用户历史发言总结长期表达风格和观点倾向，不推断真实身份隐私。"


def _history_text(history: list[dict], limit: int = 20) -> str:
    items = history[:limit]
    return "\n".join(f"{idx}. {item.get('response', '')}" for idx, item in enumerate(items, start=1))


def build_persona_prompt(history: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": PERSONA_SYSTEM},
        {
            "role": "user",
            "content": (
                "请根据下面匿名用户的历史发言，总结该用户的长期表达风格和观点倾向。\n\n"
                f"【用户历史发言】\n{_history_text(history)}\n\n"
                "请输出严格 JSON，字段如下：\n"
                "{\n"
                '  "interests": ["该用户常关注的话题"],\n'
                '  "values": ["该用户重视的价值"],\n'
                '  "stance_tendency": "该用户常见立场倾向",\n'
                '  "emotion_style": "该用户情绪表达特点",\n'
                '  "communication_style": "该用户语言表达方式",\n'
                '  "argument_style": "该用户论证习惯",\n'
                '  "typical_phrases": ["该用户常见表达短语"],\n'
                '  "persona_summary": "100字以内总结"\n'
                "}\n\n"
                "要求：只根据历史发言总结；不要编造姓名、年龄、地址等隐私；证据不足请写“证据不足”。"
            ),
        },
    ]


def extract_json_object(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("未找到JSON对象")
    return json.loads(text[start : end + 1])


def heuristic_persona(history: list[dict]) -> dict:
    responses = [item.get("response", "") for item in history if item.get("response")]
    all_text = "\n".join(responses)
    tokens = [token for token in tokenize(all_text) if len(token) >= 2]
    top_words = [word for word, _ in Counter(tokens).most_common(12)]

    values = []
    value_rules = {
        "公平": ["公平", "平等", "公正"],
        "个人选择": ["自由", "选择", "个人", "自愿"],
        "现实可行性": ["现实", "执行", "具体", "成本"],
        "安全与责任": ["风险", "责任", "安全", "后果"],
        "效率": ["效率", "方便", "省事"],
    }
    for value, cues in value_rules.items():
        if any(cue in all_text for cue in cues):
            values.append(value)
    if not values:
        values = ["证据不足"]

    communication = "表达较为简短直接"
    if any(mark in all_text for mark in ["？", "?", "难道", "怎么"]):
        communication = "常使用反问或追问表达态度"
    if any(word in all_text for word in ["哈哈", "笑死", "离谱"]):
        communication = "带有幽默吐槽和口语化表达"
    if any(word in all_text for word in ["首先", "其次", "因为", "所以"]):
        communication = "倾向使用因果和分点式论证"

    return {
        "interests": top_words[:8] or ["证据不足"],
        "values": values,
        "stance_tendency": "倾向结合具体情况表达立场" if "具体" in all_text or "一刀切" in all_text else "证据不足",
        "emotion_style": "整体理性克制" if len(all_text) > 0 else "证据不足",
        "communication_style": communication,
        "argument_style": "倾向结合现实经验和执行效果进行分析" if "执行" in all_text or "现实" in all_text else "证据不足",
        "typical_phrases": top_words[:6] or ["证据不足"],
        "persona_summary": "该用户画像由历史发言自动归纳，主要依据高频词、表达模式和价值线索生成。",
    }


def generate_persona(user: dict, use_llm: bool = False, provider: str = "deepseek", model: str = "deepseek-chat") -> dict:
    history = user.get("history", [])
    if use_llm:
        try:
            raw = llm_inference(build_persona_prompt(history), provider=provider, model=model, temperature=0.2, max_tokens=900)
            persona = extract_json_object(raw)
        except Exception:
            persona = heuristic_persona(history)
    else:
        persona = heuristic_persona(history)
    evidence_examples = [
        item.get("response", "") for item in history
        if item.get("response")
    ][:3]
    confidence = round(min(0.92, 0.45 + len(history) * 0.012), 2)
    return {
        "user_id": user["user_id"],
        "persona": persona,
        "evidence_examples": evidence_examples,
        "confidence": confidence,
        "history_sample": history[:20],
        "quality": user.get("quality", {}),
    }


def persona_to_text(persona: dict | str) -> str:
    if isinstance(persona, str):
        return persona
    parts = []
    for key in ["interests", "values", "stance_tendency", "emotion_style", "emotion_bias", "communication_style", "argument_style", "debate_strategy", "preferred_evidence", "typical_phrases", "persona_summary"]:
        value = persona.get(key, "")
        if isinstance(value, list):
            value = "、".join(map(str, value))
        parts.append(f"{key}: {value}")
    return "\n".join(parts)


def persona_card(agent: dict) -> str:
    persona = agent.get("persona", {})
    if isinstance(persona, str):
        return persona
    return (
        f"**{agent.get('role_name', agent.get('agent_id', 'Agent'))}**｜匿名ID：{agent.get('user_id', 'unknown')}\n\n"
        f"- 兴趣：{'、'.join(persona.get('interests', []))}\n"
        f"- 价值倾向：{'、'.join(persona.get('values', []))}\n"
        f"- 常见立场：{persona.get('stance_tendency', '')}\n"
        f"- 情绪风格：{persona.get('emotion_style', '')}\n"
        f"- 表达方式：{persona.get('communication_style', '')}\n"
        f"- 论证习惯：{persona.get('argument_style', '')}\n"
        f"- 情绪偏向：{persona.get('emotion_bias', '')}\n"
        f"- 辩论策略：{persona.get('debate_strategy', '')}\n"
        f"- 偏好证据：{persona.get('preferred_evidence', '')}\n"
        f"- 摘要：{persona.get('persona_summary', '')}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="根据匿名用户历史生成persona")
    parser.add_argument("--input", default="data/processed/filtered_users.jsonl")
    parser.add_argument("--output", default="data/processed/persona.jsonl")
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--provider", default="deepseek")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    users = read_jsonl(args.input)
    if args.limit:
        users = users[: args.limit]
    rows = [generate_persona(user, args.use_llm, args.provider, args.model) for user in users]
    write_jsonl(args.output, rows)
    print(f"persona生成完成：{len(rows)}")


if __name__ == "__main__":
    main()
