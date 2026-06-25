from __future__ import annotations

import json
import re
from collections import Counter

from .llm_client import llm_inference
from .persona_builder import extract_json_object


REQUIRED_KEYS = {
    "headline",
    "final_summary",
    "recommended_position",
    "conditions",
    "action_items",
    "unresolved_questions",
    "confidence_note",
}


def _top_stance(analysis: dict) -> tuple[str, int, int]:
    counts = Counter(analysis.get("stance_distribution", {}))
    if not counts:
        return "中立", 0, 0
    stance, count = counts.most_common(1)[0]
    return stance, count, sum(counts.values())


def _rule_conclusion(debate_result: dict, analysis: dict) -> dict:
    topic = debate_result.get("topic", "当前议题")
    stance, stance_count, total = _top_stance(analysis)
    focus = analysis.get("shared_focus", [])[:4]
    consensus = analysis.get("consensus", [])[:3]
    conflicts = analysis.get("conflicts", [])[:3]

    support_count = sum(
        count for name, count in analysis.get("stance_distribution", {}).items()
        if "支持" in name and "反对" not in name
    )
    oppose_count = sum(
        count for name, count in analysis.get("stance_distribution", {}).items()
        if "反对" in name or "不支持" in name
    )
    if support_count > oppose_count:
        recommendation = "在明确适用边界、责任主体和评估机制后审慎推进。"
    elif oppose_count > support_count:
        recommendation = "当前不宜直接扩大实施，应先解决主要风险并通过小范围验证。"
    else:
        recommendation = "采用分场景、可回退的试点方案，在持续评估后再决定是否扩大实施。"

    focus_text = "、".join(focus) if focus else "实施效果、风险边界与责任分配"
    consensus_text = "；".join(consensus) if consensus else "各方尚未形成可被高置信识别的明确共识"
    dominance = f"主要立场为“{stance}”（{stance_count}/{total}条发言）" if total else "立场分布尚不充分"
    summary = (
        f"围绕“{topic}”，讨论最终指向一个有条件的判断：不能只依据单一收益或风险作出一刀切决定，"
        f"应围绕{focus_text}建立可执行的边界、监督和复盘机制。{dominance}；{consensus_text}。"
    )

    unresolved = conflicts or [
        "不同场景下收益与风险如何量化比较",
        "规则执行、监督与申诉应由谁负责",
    ]
    return {
        "headline": "最终判断：以明确边界和持续评估替代一刀切结论",
        "final_summary": summary,
        "recommended_position": recommendation,
        "conditions": [
            "明确适用场景、禁止边界与例外条件",
            "设置可观察的效果与风险指标，并定期复盘",
            "保留人工监督、反馈和纠错渠道",
        ],
        "action_items": [
            "先开展小范围、可回退的试点",
            "公开责任主体、执行规则和评价标准",
            "根据试点结果调整方案并记录争议处理过程",
        ],
        "unresolved_questions": unresolved,
        "confidence_note": "该结论由发言立场、共同关注、共识与交锋关系综合生成，属于讨论归纳，不代表事实真值或专家意见。",
        "method": "rule",
    }


def _validate_grounding(result: dict, debate_result: dict, analysis: dict) -> None:
    output_text = " ".join(
        str(result.get(key, "")) for key in ["headline", "final_summary", "recommended_position"]
    )
    focus_anchors = [
        str(item) for item in (
            analysis.get("shared_focus", [])
            + analysis.get("consensus", [])
            + analysis.get("conflicts", [])
        )
        if len(str(item)) >= 2
    ]
    if focus_anchors and not any(anchor in output_text for anchor in focus_anchors):
        raise ValueError("LLM结论未保留讨论分析中的事实锚点")

    stated_counts = [int(value) for value in re.findall(r"(\d+)\s*位参与者", output_text)]
    actual_count = len(debate_result.get("agents", []))
    if stated_counts and (actual_count == 0 or any(value != actual_count for value in stated_counts)):
        raise ValueError("LLM结论中的参与者数量与讨论记录不一致")


def _llm_conclusion(
    debate_result: dict,
    analysis: dict,
    grounded_draft: dict,
    provider: str,
    model: str,
) -> dict:
    arguments = [
        {
            "agent": item.get("agent"),
            "claim": item.get("claim"),
            "stance": item.get("stance"),
            "evidence_type": item.get("evidence_type"),
        }
        for item in analysis.get("arguments", [])[-16:]
    ]
    prompt = f"""
你是中立的圆桌讨论总结编辑。下方“有据草稿”已由规则系统根据讨论记录生成。
你的任务仅是改善表述和结构，必须保留草稿中的事实范围，不得增加新场景、新风险、新数字、新共识或新分歧，不得把多数意见写成全体共识。
议题：{debate_result.get("topic", "")}
资料摘要：{debate_result.get("summary", "")}
立场分布：{analysis.get("stance_distribution", {})}
共同关注：{analysis.get("shared_focus", [])}
已识别共识：{analysis.get("consensus", [])}
已识别分歧：{analysis.get("conflicts", [])}
主要论点：{arguments}
有据草稿：{json.dumps(grounded_draft, ensure_ascii=False)}

仅输出JSON对象，字段必须为：
headline: 一句话标题
final_summary: 150至260字总结性言论
recommended_position: 建议采用的总体立场
conditions: 2至4条实施条件数组
action_items: 2至4条行动建议数组
unresolved_questions: 1至4条未决问题数组
confidence_note: 对结论适用范围与不确定性的说明
""".strip()
    raw = llm_inference(
        [{"role": "user", "content": prompt}],
        provider=provider,
        model=model,
        temperature=0.2,
        max_tokens=1000,
    )
    result = extract_json_object(raw)
    if not REQUIRED_KEYS.issubset(result):
        raise ValueError("LLM结论缺少必要字段")
    for key in ["conditions", "action_items", "unresolved_questions"]:
        if not isinstance(result.get(key), list):
            raise ValueError(f"LLM结论字段 {key} 必须为数组")
    _validate_grounding(result, debate_result, analysis)
    result["method"] = "llm"
    return result


def generate_conclusion(
    debate_result: dict,
    analysis: dict,
    use_llm: bool = False,
    provider: str = "deepseek",
    model: str = "deepseek-chat",
) -> dict:
    """Generate an executive conclusion with a deterministic fallback."""
    grounded_draft = _rule_conclusion(debate_result, analysis)
    if use_llm:
        try:
            return _llm_conclusion(debate_result, analysis, grounded_draft, provider, model)
        except Exception as exc:
            result = grounded_draft
            result["fallback_reason"] = str(exc)
            return result
    return grounded_draft
