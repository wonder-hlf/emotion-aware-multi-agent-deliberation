from __future__ import annotations

from datetime import datetime

from .debate_agent import states_to_text


def generate_report(debate_result: dict, analysis: dict, scores: dict, conclusion: dict | None = None) -> str:
    conclusion = conclusion or {}
    lines = [
        f"# {debate_result['topic']}",
        "",
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 一、讨论最终结论",
        f"### {conclusion.get('headline', '尚未生成最终结论')}",
        conclusion.get("final_summary", "尚未生成总结性言论。"),
        "",
        f"- 建议立场：{conclusion.get('recommended_position', '尚未生成')}",
        f"- 结论方法：{conclusion.get('method', 'unknown')}",
        f"- 置信说明：{conclusion.get('confidence_note', '该结论仅用于讨论归纳。')}",
        "",
        "### 实施条件",
    ]
    lines.extend(f"- {item}" for item in conclusion.get("conditions", []) or ["尚未生成"])
    lines.extend(["", "### 行动建议"])
    lines.extend(f"- {item}" for item in conclusion.get("action_items", []) or ["尚未生成"])
    lines.extend(["", "### 仍未解决的问题"])
    lines.extend(f"- {item}" for item in conclusion.get("unresolved_questions", []) or ["尚未生成"])
    lines.extend([
        "",
        "## 二、资料摘要",
        debate_result.get("summary", ""),
        "",
        "## 三、关键词",
        "、".join(debate_result.get("keywords", [])),
        "",
        "## 四、资料情绪识别",
        f"- 标签：{debate_result.get('source_emotion', {}).get('label', '')}",
        f"- 中文含义：{debate_result.get('source_emotion', {}).get('label_zh', '')}",
        f"- 置信度：{debate_result.get('source_emotion', {}).get('confidence', '')}",
        f"- 模型来源：{debate_result.get('source_emotion', {}).get('source', '')}",
        "",
        "## 五、模板Agent画像与当前 latent states",
    ])

    for agent in debate_result.get("agents", []):
        lines.extend([
            f"### {agent['role_name']}（{agent['user_id']}）",
            f"- Persona摘要：{agent.get('persona', {}).get('persona_summary', '') if isinstance(agent.get('persona'), dict) else agent.get('persona', '')}",
            f"- 价值倾向：{'、'.join(agent.get('persona', {}).get('values', [])) if isinstance(agent.get('persona'), dict) else ''}",
            f"- 表达方式：{agent.get('persona', {}).get('communication_style', '') if isinstance(agent.get('persona'), dict) else ''}",
            "",
            "```text",
            states_to_text(agent.get("latent_states", {})),
            "```",
            "",
        ])

    lines.extend(["## 六、多轮圆桌辩论"])
    for speech in debate_result.get("speeches", []):
        emotion = speech.get("emotion", {})
        lines.append(
            f"- 第{speech['round']}轮｜{speech['agent']}｜"
            f"generation={speech.get('generation_source', 'unknown')}｜"
            f"max_similarity={speech.get('max_previous_similarity', 0)}｜"
            f"emotion={emotion.get('label', '')}({emotion.get('confidence', '')})："
            f"{speech['content']}"
        )

    lines.extend(["", "## 七、Agent逐轮情绪轨迹"])
    for agent, trajectory in debate_result.get("emotion_trajectories", {}).items():
        route = " → ".join(f"{item.get('round')}:{item.get('label')}" for item in trajectory)
        lines.append(f"- {agent}：{route}")

    lines.extend(["", "## 八、情绪分布分析"])
    lines.append(f"- 全局情绪分布：{analysis.get('emotion_distribution', {})}")
    lines.append(f"- 分Agent情绪分布：{analysis.get('emotion_by_agent', {})}")
    lines.append(f"- 分轮次情绪分布：{analysis.get('emotion_by_round', {})}")

    lines.extend(["", "## 九、逐条发言论证结构"])
    for arg in analysis.get("arguments", []):
        lines.extend([
            f"### 第{arg['round']}轮｜{arg['agent']}",
            f"- Claim：{arg['claim']}",
            f"- Reason：{arg.get('reason') or '未显式给出完整理由'}",
            f"- Evidence：{'、'.join(arg.get('evidence', [])) or arg.get('evidence_type', '')}",
            f"- Evidence refs：{arg.get('evidence_refs', [])}",
            f"- Rebuttal：{arg.get('rebuttal') or '无显式反驳'}",
            f"- Stance：{arg['stance']}",
            f"- Fallacy/Risk：{'、'.join(arg.get('fallacies', [])) or '未检测到明显模式'}",
            "",
        ])

    lines.extend(["## 十、交锋关系"])
    if analysis.get("clashes"):
        for edge in analysis["clashes"]:
            lines.append(f"- {edge['source']} --{edge['relation']}--> {edge['target']}；共享焦点：{'、'.join(edge['shared_terms'])}")
    else:
        lines.append("暂无明显交锋边。")

    lines.extend(["", "## 十一、立场分布"])
    for stance, count in analysis.get("stance_distribution", {}).items():
        lines.append(f"- {stance}：{count}")

    lines.extend(["", "## 十二、共同关注与共识"])
    lines.append(f"- 共同关注词项：{'、'.join(analysis.get('shared_focus', [])) or '未检测到'}")
    if analysis.get("consensus"):
        for item in analysis["consensus"]:
            lines.append(f"- {item}")
    else:
        lines.append("- 未检测到高置信度共识。")

    lines.extend(["", "## 十三、分歧"])
    if analysis.get("conflicts"):
        for item in analysis["conflicts"]:
            lines.append(f"- {item}")
    else:
        lines.append("- 未检测到高置信度分歧。")

    lines.extend(["", "## 十四、Debatrix式多维评分"])
    for agent, score in scores.items():
        lines.append(
            f"- {agent}：Overall {score['overall']}｜Argument {score['argument']}｜Source {score['source']}｜"
            f"Language {score['language']}｜Clash {score['clash']}｜Persona {score['persona_consistency']}｜State {score['state_consistency']}｜"
            f"Emotion Consistency {score.get('emotion_consistency', '')}｜Emotion Stability {score.get('emotion_stability', '')}"
        )

    lines.extend([
        "",
        "## 十五、方法说明",
        "本系统使用内置模板构建Agent长期persona，使用SMP2020-EWECT微博情绪分类数据训练中文情绪识别模型。资料情绪与Agent情绪分开保存；每次Agent发言后重新识别情绪，并更新belief、goal、stance、emotion和communication。辩论结束后，系统使用规则、显式回复关系和词项相似度辅助解析claim、reason、evidence和rebuttal。",
        f"分析器说明：{analysis.get('analysis_method', '')}",
        "",
        "## 十六、实验观察",
        "可以对比各Agent逐轮情绪标签变化、情绪置信度、立场变化和交锋关系，分析不同模板persona面对相同议题时的动态状态差异。",
        "",
        "## 十七、局限性与未来改进",
        "SMP2020-EWECT提供微博文本情绪标签，不提供稳定用户ID或用户历史，因此不能用于学习真实用户persona。当前persona来自系统模板；latent states是模型推断的可解释中间表示，不等同于真实心理状态。",
    ])
    return "\n".join(lines)
