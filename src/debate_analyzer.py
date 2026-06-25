from __future__ import annotations

from collections import Counter, defaultdict

from .stance_analyzer import classify_stance
from .text_preprocess import split_sentences, tokenize


REASON_CUES = ["因为", "所以", "原因", "导致", "因此", "这意味着", "从而"]
REBUTTAL_CUES = ["但是", "但", "不过", "反而", "我想回应", "不同意", "忽略了", "有一部分道理"]
SUPPORT_CUES = ["同意", "赞同", "补充", "说得有道理"]
EVIDENCE_CUES = ["资料", "摘要", "提到", "显示", "根据", "研究", "数据", "案例"]
CLAIM_CUES = ["我认为", "我的判断", "支持", "反对", "应该", "不应该", "需要", "关键", "立场", "建议"]
EMOTION_ONLY_CUES = ["我真的很担心", "我很开心", "我会觉得难过", "有点离谱", "保持开放"]
PLACEHOLDERS = {"未显式给出完整理由", "无显式反驳", "暂无明显交锋边"}
GENERIC_TERM_CUES = [
    "用户认为",
    "这个说法有一部分道理",
    "不能只看表面态度",
    "与此同时",
    "有点离谱",
    "先承认问题",
    "具体执行条件判断",
    "资料中的现实影响",
]
RISK_PATTERNS = {
    "绝对化表达风险": ["所有", "必须", "完全", "一定", "绝对"],
    "情绪化表达风险": ["气死", "恶心", "无语", "离谱"],
    "二分法表达风险": ["要么", "要不", "只有", "不是...就是"],
}


def _tokens(text: str) -> set[str]:
    if text in PLACEHOLDERS:
        return set()
    return {
        token for token in tokenize(text)
        if token not in PLACEHOLDERS and not any(cue in token for cue in GENERIC_TERM_CUES)
    }


def _overlap(left: str, right: str) -> tuple[set[str], float]:
    a, b = _tokens(left), _tokens(right)
    shared = a & b
    return shared, len(shared) / max(1, len(a | b))


def _select_claim(sentences: list[str], content: str) -> str:
    if not sentences:
        return content
    scored = []
    for index, sentence in enumerate(sentences):
        score = sum(2 for cue in CLAIM_CUES if cue in sentence)
        score += 1 if index == 0 else 0
        score -= sum(2 for cue in EMOTION_ONLY_CUES if cue in sentence)
        scored.append((score, -index, sentence))
    return max(scored)[2]


def _source_refs(content: str, source_chunks: list[dict]) -> list[dict]:
    refs = []
    for chunk in source_chunks:
        shared, similarity = _overlap(content, chunk.get("text", ""))
        if len(shared) >= 2 and similarity >= 0.08:
            refs.append({
                "chunk_id": chunk.get("chunk_id", ""),
                "shared_terms": sorted(shared)[:6],
                "similarity": round(similarity, 3),
            })
    return sorted(refs, key=lambda item: item["similarity"], reverse=True)[:3]


def mine_argument(
    speech: dict,
    source_keywords: list[str],
    previous_contents: list[str] | None = None,
    source_chunks: list[dict] | None = None,
) -> dict:
    content = speech["content"]
    previous_text = " ".join(previous_contents or [])
    sentences = split_sentences(content)
    claim = _select_claim(sentences, content)
    reason = next((sentence for sentence in sentences if any(cue in sentence for cue in REASON_CUES)), None)
    rebuttal = next((sentence for sentence in sentences if any(cue in sentence for cue in REBUTTAL_CUES)), None)
    evidence_terms = [keyword for keyword in source_keywords if keyword in content]
    evidence_refs = _source_refs(content, source_chunks or [])
    explicitly_cites_source = any(cue in content for cue in EVIDENCE_CUES)
    if evidence_refs and explicitly_cites_source:
        evidence_type = "source-grounded"
    elif evidence_terms or evidence_refs:
        evidence_type = "topic-related"
    else:
        evidence_type = "experience-or-assertion"
    risks = [name for name, cues in RISK_PATTERNS.items() if any(cue in content for cue in cues)]
    current_tokens = _tokens(content)
    previous_tokens = _tokens(previous_text)
    new_ratio = len(current_tokens - previous_tokens) / max(1, len(current_tokens))
    return {
        "round": speech["round"],
        "agent": speech["agent"],
        "agent_id": speech["agent_id"],
        "content": content,
        "claim": claim,
        "reason": reason,
        "evidence": evidence_terms,
        "evidence_refs": evidence_refs,
        "evidence_type": evidence_type,
        "rebuttal": rebuttal,
        "reply_to": speech.get("reply_to"),
        "stance": classify_stance(content, fallback=_state_stance(speech)),
        "fallacies": risks,
        "new_information": new_ratio >= 0.25,
        "new_information_ratio": round(new_ratio, 3),
        "latent_states": speech.get("latent_states", {}),
    }


def _state_stance(speech: dict) -> str:
    state = speech.get("latent_states", {}).get("stance", {})
    if isinstance(state, dict):
        return state.get("state", "中立")
    return str(state or "中立")


def _relation(current: dict, previous: dict) -> str:
    if current.get("rebuttal") or current["stance"] != previous["stance"]:
        return "rebut"
    if any(cue in current["content"] for cue in SUPPORT_CUES):
        return "support"
    return "respond"


def build_clash_graph(arguments: list[dict]) -> list[dict]:
    edges = []
    for index, current in enumerate(arguments):
        candidates = [previous for previous in arguments[:index] if previous["agent_id"] != current["agent_id"]]
        if not candidates:
            continue
        target = None
        if current.get("reply_to"):
            target = next((item for item in reversed(candidates) if item["agent"] == current["reply_to"]), None)
        if target is None:
            ranked = []
            for previous in candidates:
                shared, similarity = _overlap(current["claim"] + (current.get("reason") or ""), previous["claim"] + (previous.get("reason") or ""))
                if len(shared) >= 2 and similarity >= 0.1:
                    ranked.append((similarity, previous, shared))
            if ranked:
                _, target, _ = max(ranked, key=lambda item: item[0])
        if target is None:
            continue
        shared, similarity = _overlap(current["claim"] + (current.get("reason") or ""), target["claim"] + (target.get("reason") or ""))
        edges.append({
            "source": current["agent"],
            "target": target["agent"],
            "relation": _relation(current, target),
            "shared_terms": sorted(shared)[:6],
            "similarity": round(similarity, 3),
            "from_round": current["round"],
            "to_round": target["round"],
            "explicit_reply": bool(current.get("reply_to")),
        })
    return edges


def _consensus(arguments: list[dict]) -> list[str]:
    items = []
    seen = set()
    for index, current in enumerate(arguments):
        for previous in arguments[:index]:
            if current["agent_id"] == previous["agent_id"] or current["stance"] != previous["stance"]:
                continue
            shared, similarity = _overlap(current["claim"], previous["claim"])
            if len(shared) < 2 or similarity < 0.18:
                continue
            key = tuple(sorted(shared)[:5])
            if key in seen:
                continue
            seen.add(key)
            items.append(f"{current['agent']}与{previous['agent']}对“{'、'.join(key)}”持相近立场（{current['stance']}）")
    return items[:5]


def _conflicts(clashes: list[dict]) -> list[str]:
    items = []
    seen = set()
    for edge in clashes:
        if edge["relation"] != "rebut":
            continue
        focus = "、".join(edge["shared_terms"]) or "相关主张"
        value = f"{edge['source']}与{edge['target']}围绕“{focus}”存在立场交锋"
        if value not in seen:
            seen.add(value)
            items.append(value)
    return items[:8]


def analyze_debate(debate_result: dict) -> dict:
    speeches = debate_result["speeches"]
    keywords = debate_result.get("keywords", [])
    source_chunks = debate_result.get("source_chunks", [])
    arguments = []
    previous_contents = []
    for speech in speeches:
        argument = mine_argument(speech, keywords, previous_contents, source_chunks)
        arguments.append(argument)
        previous_contents.append(speech.get("content", ""))
    clashes = build_clash_graph(arguments)
    stance_distribution = Counter(argument["stance"] for argument in arguments)
    emotion_distribution = Counter(speech.get("emotion", {}).get("label", "unknown") for speech in speeches)
    emotion_by_agent = defaultdict(Counter)
    emotion_by_round = defaultdict(Counter)
    for speech in speeches:
        label = speech.get("emotion", {}).get("label", "unknown")
        emotion_by_agent[speech["agent"]][label] += 1
        emotion_by_round[str(speech["round"])][label] += 1

    keyword_by_agent = defaultdict(Counter)
    for argument in arguments:
        keyword_by_agent[argument["agent"]].update(_tokens(argument["claim"] + (argument.get("reason") or "")))
    common_terms = Counter()
    for counter in keyword_by_agent.values():
        common_terms.update(set(counter.keys()))
    shared_focus = [term for term, count in common_terms.most_common(10) if count >= 2][:8]

    return {
        "arguments": arguments,
        "clashes": clashes,
        "stance_distribution": dict(stance_distribution),
        "emotion_distribution": dict(emotion_distribution),
        "emotion_by_agent": {agent: dict(counts) for agent, counts in emotion_by_agent.items()},
        "emotion_by_round": {round_id: dict(counts) for round_id, counts in emotion_by_round.items()},
        "shared_focus": shared_focus,
        "consensus": _consensus(arguments),
        "conflicts": _conflicts(clashes),
        "analysis_method": "规则抽取 + 显式回复关系 + 词项相似度；结果为辅助分析，不等同于人工标注真值。",
    }
