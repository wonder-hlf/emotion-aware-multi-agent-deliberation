from .discussion_memory import DiscussionMemory
from .llm_client import llm_inference


STANCE_CLAIMS = {
    "支持": ["应当积极利用", "关键是建立规范，而不是简单排斥", "它能带来明显的效率和机会"],
    "反对": ["不能忽视它带来的长期风险", "如果缺少边界，问题会被持续放大", "短期便利可能掩盖能力和公平损失"],
    "中立": ["需要分场景讨论", "不能只看单一收益或单一风险", "重点是找到可执行的平衡条件"],
    "谨慎支持": ["可以使用，但必须有边界", "真实场景里便利很重要，但执行规则也重要", "我更支持有限度、可解释的使用"],
    "审慎观察": ["目前还需要更多证据", "应把事实、推断和价值判断分开", "结论不能走在证据前面"],
    "条件支持": ["要看它是否照顾到不同群体", "只有在不伤害公平和人的发展时才值得支持", "制度设计要保留人的选择空间"],
}


def _stance_claim(stance: str, round_id: int) -> str:
    claims = STANCE_CLAIMS.get(stance, STANCE_CLAIMS["中立"])
    return claims[(round_id - 1) % len(claims)]


def _template_speech(topic: str, keywords: list[str], persona: dict, round_id: int, rounds: int, reply_to: str | None) -> str:
    keyword_text = "、".join(keywords[:5]) if keywords else "资料中的核心信息"
    claim = _stance_claim(persona["stance"], round_id)

    if round_id == 1:
        return (
            f"我是{persona['name']}。基于资料摘要，{claim}。我最关注的是{persona['focus']}，"
            f"尤其是“{keyword_text}”这些关键词背后的实际需求。"
        )
    if round_id == rounds:
        return (
            f"回应前面的讨论，我的最终看法是：{claim}。我同意议题不能被简单化，"
            f"但仍要把{persona['values'][0]}和{persona['concerns'][0]}同时纳入判断。"
            f"如果要形成结论，我建议围绕资料中提到的核心问题制定清晰边界。"
        )
    return (
        f"我想回应{reply_to}的观点。对方提醒了一个重要角度，但从{persona['identity']}的角度看，"
        f"{claim}。资料中提到的“{keyword_text}”说明这个问题既有现实需求，也存在代价，"
        f"所以讨论不能停留在态度表态。"
    )


def _llm_speech(
    topic: str,
    summary: str,
    keywords: list[str],
    persona: dict,
    round_id: int,
    rounds: int,
    previous: list[dict],
    provider: str,
    model: str,
) -> str:
    history = "\n".join(f"{item['agent']}：{item['content']}" for item in previous[-6:]) or "暂无历史发言"
    messages = [
        {
            "role": "system",
            "content": (
                "你是虚拟圆桌讨论系统中的一个Agent。请严格保持给定身份、立场、价值观和表达风格。"
                "回答必须基于用户提供的资料摘要和关键词，不要编造外部事实。"
                "输出一段中文发言，80到160字，不要使用列表，不要自称AI。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"议题：{topic}\n"
                f"资料摘要：{summary}\n"
                f"关键词：{'、'.join(keywords[:8])}\n"
                f"当前轮次：第{round_id}/{rounds}轮\n"
                f"历史发言：\n{history}\n\n"
                f"Agent画像：\n"
                f"姓名：{persona['name']}\n"
                f"身份：{persona['identity']}\n"
                f"立场：{persona['stance']}\n"
                f"价值观：{'、'.join(persona.get('values', []))}\n"
                f"关注风险：{'、'.join(persona.get('concerns', []))}\n"
                f"表达风格：{persona['communication_style']}\n"
                f"讨论焦点：{persona['focus']}\n\n"
                "请生成该Agent在本轮的自然发言。"
            ),
        },
    ]
    return llm_inference(messages=messages, provider=provider, model=model, temperature=0.7, max_tokens=360)


def generate_discussion(
    topic: str,
    summary: str,
    keywords: list[str],
    personas: list[dict],
    rounds: int = 3,
    use_llm: bool = False,
    llm_provider: str = "deepseek",
    llm_model: str = "deepseek-chat",
) -> tuple[list[dict], DiscussionMemory]:
    memory = DiscussionMemory()

    for round_id in range(1, rounds + 1):
        for persona in personas:
            previous = memory.recent_speeches(3)
            reply_to = previous[-1]["agent"] if round_id > 1 and previous else None
            try:
                if use_llm:
                    content = _llm_speech(
                        topic=topic,
                        summary=summary,
                        keywords=keywords,
                        persona=persona,
                        round_id=round_id,
                        rounds=rounds,
                        previous=memory.speeches,
                        provider=llm_provider,
                        model=llm_model,
                    )
                else:
                    content = _template_speech(topic, keywords, persona, round_id, rounds, reply_to)
            except Exception as exc:
                content = _template_speech(topic, keywords, persona, round_id, rounds, reply_to)
                content += f"（API增强暂不可用，已使用本地模板生成。）"

            speech = {
                "round": round_id,
                "agent": persona["name"],
                "agent_id": persona["id"],
                "stance": persona["stance"],
                "reply_to": reply_to,
                "content": content,
            }
            memory.add_speech(speech)

    return memory.speeches, memory


def answer_followup(question: str, target: str, topic: str, summary: str, personas: list[dict], memory: DiscussionMemory) -> list[dict]:
    targets = personas if target == "所有Agent" else [p for p in personas if p["name"] == target]
    answers = []
    for persona in targets:
        prior = memory.speeches_by_agent(persona["name"])
        prior_note = prior[-1]["content"] if prior else summary
        content = (
            f"针对你的追问“{question}”，我的回答是：我仍然会从{persona['focus']}出发。"
            f"结合我刚才的观点，{prior_note[:80]}。进一步说，这个问题需要把"
            f"{persona['values'][0]}和{persona['concerns'][0]}放在一起衡量，不能只看单边收益。"
        )
        speech = {
            "round": "追问",
            "agent": persona["name"],
            "agent_id": persona["id"],
            "stance": persona["stance"],
            "reply_to": "用户",
            "content": content,
        }
        memory.add_speech(speech)
        answers.append(speech)
    return answers


def answer_followup_llm(
    question: str,
    target: str,
    topic: str,
    summary: str,
    personas: list[dict],
    memory: DiscussionMemory,
    provider: str = "deepseek",
    model: str = "deepseek-chat",
) -> list[dict]:
    targets = personas if target == "所有Agent" else [p for p in personas if p["name"] == target]
    answers = []
    history = "\n".join(f"{item['agent']}：{item['content']}" for item in memory.recent_speeches(8))
    for persona in targets:
        try:
            content = llm_inference(
                provider=provider,
                model=model,
                temperature=0.7,
                max_tokens=360,
                messages=[
                    {
                        "role": "system",
                        "content": "你是虚拟圆桌讨论中的Agent。保持角色画像，基于资料和历史讨论回答用户追问。输出中文一段话，80到160字。",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"议题：{topic}\n资料摘要：{summary}\n历史讨论：\n{history}\n"
                            f"用户追问：{question}\n"
                            f"Agent：{persona['name']}，身份：{persona['identity']}，立场：{persona['stance']}，"
                            f"表达风格：{persona['communication_style']}，关注焦点：{persona['focus']}\n"
                            "请生成回应。"
                        ),
                    },
                ],
            )
        except Exception:
            prior = memory.speeches_by_agent(persona["name"])
            prior_note = prior[-1]["content"] if prior else summary
            content = (
                f"针对你的追问“{question}”，我的回答是：我仍然会从{persona['focus']}出发。"
                f"结合我刚才的观点，{prior_note[:80]}。进一步说，这个问题需要把"
                f"{persona['values'][0]}和{persona['concerns'][0]}放在一起衡量，不能只看单边收益。"
                "（API增强暂不可用，已使用本地模板生成。）"
            )

        speech = {
            "round": "追问",
            "agent": persona["name"],
            "agent_id": persona["id"],
            "stance": persona["stance"],
            "reply_to": "用户",
            "content": content,
        }
        memory.add_speech(speech)
        answers.append(speech)
    return answers
