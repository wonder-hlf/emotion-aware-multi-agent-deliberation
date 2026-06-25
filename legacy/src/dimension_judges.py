from collections import defaultdict


def judge_dimensions(analyses: list[dict]) -> dict:
    agent_stats = defaultdict(lambda: {
        "speech_count": 0,
        "evidence_count": 0,
        "response_count": 0,
        "conflict_count": 0,
        "opinion_count": 0,
    })

    for analysis in analyses:
        stats = agent_stats[analysis["agent"]]
        stats["speech_count"] += 1
        stats["evidence_count"] += len(analysis.get("evidence_used", []))
        stats["response_count"] += 1 if analysis.get("responds_to") else 0
        stats["conflict_count"] += len(analysis.get("conflict_points", []))
        stats["opinion_count"] += len(analysis.get("opinions", []))

    result = {}
    for agent, stats in agent_stats.items():
        speech_count = max(stats["speech_count"], 1)
        evidence_score = min(10, round(4 + stats["evidence_count"] / speech_count * 2, 1))
        interaction_score = min(10, round(4 + stats["response_count"] / speech_count * 4, 1))
        opinion_score = min(10, round(4 + stats["opinion_count"] / speech_count * 2, 1))
        balance_score = min(10, round(6 + min(stats["conflict_count"], 3), 1))
        result[agent] = {
            "观点明确度": opinion_score,
            "资料依据": evidence_score,
            "互动回应": interaction_score,
            "分歧意识": balance_score,
            "综合评分": round((opinion_score + evidence_score + interaction_score + balance_score) / 4, 1),
        }
    return result
