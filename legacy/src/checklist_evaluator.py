def default_checklist(agent_count: int, rounds: int) -> list[str]:
    return [
        "是否提取出不少于5个关键词",
        f"是否生成不少于{agent_count}个Agent",
        f"是否完成不少于{rounds}轮讨论",
        "是否包含支持、反对或中立等多种立场",
        "是否输出每个Agent的核心观点",
        "是否输出共识点",
        "是否输出分歧点",
        "是否生成最终报告内容",
    ]


def evaluate_output(
    keywords: list[str],
    personas: list[dict],
    speeches: list[dict],
    analyses: list[dict],
    consensus_result: dict,
    report_text: str,
    expected_agents: int,
    expected_rounds: int,
) -> dict:
    stance_set = {analysis.get("stance") for analysis in analyses}
    agent_names = {speech["agent"] for speech in speeches}
    round_values = {speech["round"] for speech in speeches if isinstance(speech["round"], int)}

    checks = [
        ("是否提取出不少于5个关键词", len(keywords) >= 5),
        (f"是否生成不少于{expected_agents}个Agent", len(personas) >= expected_agents),
        (f"是否完成不少于{expected_rounds}轮讨论", len(round_values) >= expected_rounds),
        ("是否包含支持、反对或中立等多种立场", len(stance_set) >= 2),
        ("是否输出每个Agent的核心观点", len(agent_names) > 0 and all(any(a["agent"] == name for a in analyses) for name in agent_names)),
        ("是否输出共识点", bool(consensus_result.get("consensus"))),
        ("是否输出分歧点", bool(consensus_result.get("conflicts"))),
        ("是否生成最终报告内容", len(report_text.strip()) > 100),
    ]
    passed = sum(1 for _, ok in checks if ok)
    return {
        "checks": [{"item": item, "passed": ok} for item, ok in checks],
        "passed": passed,
        "total": len(checks),
        "score": round(passed / len(checks), 4),
    }
