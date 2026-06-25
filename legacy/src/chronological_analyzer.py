from .keyword_extractor import extract_keywords
from .opinion_extractor import extract_opinions
from .stance_analyzer import classify_stance


def analyze_speech(speech: dict, source_keywords: list[str], previous_analyses: list[dict] | None = None) -> dict:
    content = speech["content"]
    stance = classify_stance(content, fallback=speech.get("stance", "中立"))
    opinions = extract_opinions(content, max_items=2)
    speech_keywords = extract_keywords(content, top_k=5)

    evidence = [kw for kw in source_keywords if kw in content]
    conflicts = []
    consensus = []

    previous_analyses = previous_analyses or []
    if previous_analyses:
        prior_keywords = {kw for analysis in previous_analyses[-4:] for kw in analysis.get("keywords", [])}
        overlap = sorted(set(speech_keywords) & prior_keywords)
        if overlap:
            consensus.append("共同关注：" + "、".join(overlap[:3]))

        prior_stances = {analysis.get("stance") for analysis in previous_analyses[-4:]}
        if stance in {"支持", "谨慎支持"} and "反对" in prior_stances:
            conflicts.append("收益与风险的权衡")
        if stance == "反对" and ({"支持", "谨慎支持"} & prior_stances):
            conflicts.append("风险控制与现实便利的冲突")

    return {
        "round": speech["round"],
        "agent": speech["agent"],
        "stance": stance,
        "main_opinion": opinions[0] if opinions else content[:80],
        "opinions": opinions,
        "keywords": speech_keywords,
        "evidence_used": evidence,
        "responds_to": speech.get("reply_to"),
        "consensus_points": consensus,
        "conflict_points": conflicts,
    }


def analyze_chronologically(speeches: list[dict], source_keywords: list[str]) -> list[dict]:
    analyses = []
    for speech in speeches:
        analyses.append(analyze_speech(speech, source_keywords, analyses))
    return analyses
