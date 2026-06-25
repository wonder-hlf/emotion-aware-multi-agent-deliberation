from collections import Counter, defaultdict


def summarize_consensus_conflicts(analyses: list[dict]) -> dict:
    keyword_counter = Counter()
    stance_by_agent = {}
    conflict_counter = Counter()

    for analysis in analyses:
        stance_by_agent[analysis["agent"]] = analysis["stance"]
        keyword_counter.update(analysis.get("keywords", []))
        conflict_counter.update(analysis.get("conflict_points", []))

    common_keywords = [kw for kw, count in keyword_counter.most_common(8) if count >= 2]
    consensus = [f"多个Agent都关注“{kw}”" for kw in common_keywords[:5]]
    if not consensus:
        consensus = ["各方都承认议题需要结合具体情境分析"]

    stance_groups: dict[str, list[str]] = defaultdict(list)
    for agent, stance in stance_by_agent.items():
        stance_groups[stance].append(agent)

    conflicts = [item for item, _ in conflict_counter.most_common(5)]
    if not conflicts and len(stance_groups) > 1:
        conflicts = ["不同立场Agent对议题收益、风险和边界的判断不同"]

    return {
        "stance_distribution": {stance: len(agents) for stance, agents in stance_groups.items()},
        "stance_agents": dict(stance_groups),
        "consensus": consensus,
        "conflicts": conflicts,
        "common_keywords": common_keywords,
    }
