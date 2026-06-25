from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

from .emotion_classifier import EmotionClassifier, get_default_emotion_classifier
from .llm_client import llm_inference
from .novelty import max_history_similarity, repeated_openings
from .persona_builder import persona_to_text
from .retrieval import retrieve_related_history
from .state_extractor import extract_latent_states, generate_topic_states
from .text_preprocess import split_sentences, tokenize


def states_to_text(states: dict) -> str:
    lines = []
    for key in ["belief", "goal", "value", "stance", "emotion", "communication"]:
        value = states.get(key, {})
        state = value.get("state", value) if isinstance(value, dict) else value
        lines.append(f"{key}: {state}")
    return "\n".join(lines)


@dataclass
class PersonaDebateAgent:
    agent_id: str
    user_id: str
    role_name: str
    persona: dict
    history: list[dict]
    use_llm: bool = False
    provider: str = "deepseek"
    model: str = "deepseek-chat"
    latent_states: dict = field(default_factory=dict)
    related_history: list[dict] = field(default_factory=list)
    emotion_classifier: EmotionClassifier | None = field(default=None, repr=False)
    emotion_trajectory: list[dict] = field(default_factory=list)
    enable_emotion: bool = True
    enable_latent_states: bool = True
    enable_related_history: bool = True
    topic_prepared: bool = False

    @classmethod
    def from_config(
        cls,
        config: dict,
        use_llm: bool = False,
        provider: str = "deepseek",
        model: str = "deepseek-chat",
        enable_emotion: bool = True,
        enable_latent_states: bool = True,
        enable_related_history: bool = True,
    ) -> "PersonaDebateAgent":
        return cls(
            agent_id=config.get("agent_id", config.get("user_id", "")),
            user_id=config["user_id"],
            role_name=config.get("role_name", config.get("agent_id", "匿名用户Agent")),
            persona=config.get("persona", {}),
            history=config.get("history", []),
            use_llm=use_llm,
            provider=provider,
            model=model,
            enable_emotion=enable_emotion,
            enable_latent_states=enable_latent_states,
            enable_related_history=enable_related_history,
        )

    def prepare_for_topic(self, topic: str, summary: str, top_k: int = 5, source_emotion: dict | None = None) -> None:
        if self.emotion_classifier is None:
            self.emotion_classifier = get_default_emotion_classifier()
        query = f"{topic}\n{summary}"
        self.related_history = retrieve_related_history(query, self.history, top_k=top_k) if self.enable_related_history else []
        if self.enable_latent_states:
            self.latent_states = generate_topic_states(
                persona=self.persona,
                topic=topic,
                summary=summary,
                related_history=[item.get("response", "") for item in self.related_history],
                use_llm=self.use_llm,
                provider=self.provider,
                model=self.model,
                source_emotion=source_emotion,
            )
            if not self.enable_emotion:
                self.latent_states["emotion"] = {"state": "未建模", "evidence": "", "confidence": 0.0, "source": "ablation"}
        else:
            self.latent_states = {}
        self.emotion_trajectory = []
        self.topic_prepared = True

    def generate_speech(self, topic: str, summary: str, round_id: int, total_rounds: int, debate_history: list[dict], stage: str = "") -> dict:
        if not self.topic_prepared:
            self.prepare_for_topic(topic, summary)
        generation_source = "template"
        generation_attempts = 1
        fallback_reason = ""
        if self.use_llm:
            try:
                content, generation_attempts = self._generate_speech_llm(
                    topic, summary, round_id, total_rounds, debate_history, stage
                )
                generation_source = "llm" if generation_attempts == 1 else "llm_rewritten"
            except Exception as exc:
                content = self._generate_speech_template(topic, summary, round_id, total_rounds, debate_history, stage)
                generation_source = "template_fallback"
                fallback_reason = str(exc)
        else:
            content = self._generate_speech_template(topic, summary, round_id, total_rounds, debate_history, stage)

        max_similarity = round(max_history_similarity(content, debate_history), 4)
        emotion = self._predict_emotion(content)
        self._update_dynamic_states(topic, summary, content, emotion)
        emotion_point = {"round": round_id, "stage": stage, "agent": self.role_name, **emotion}
        self.emotion_trajectory.append(emotion_point)
        reply_to = None
        if stage == "rebuttal" and debate_history:
            named_targets = [
                item["agent"] for item in reversed(debate_history)
                if item.get("agent") != self.role_name and item.get("agent", "") in content
            ]
            reply_to = named_targets[0] if named_targets else debate_history[-1]["agent"]
        return {
            "round": round_id,
            "agent_id": self.agent_id,
            "user_id": self.user_id,
            "agent": self.role_name,
            "content": content,
            "stage": stage,
            "latent_states": deepcopy(self.latent_states),
            "emotion": emotion,
            "emotion_prediction": emotion,
            "related_history": self.related_history[:3],
            "reply_to": reply_to,
            "generation_source": generation_source,
            "generation_attempts": generation_attempts,
            "max_previous_similarity": max_similarity,
            "fallback_reason": fallback_reason,
        }

    def _predict_emotion(self, content: str) -> dict:
        if not self.enable_emotion:
            return {
                "label": "neutral",
                "label_zh": "未使用情绪分类器",
                "confidence": 0.0,
                "scores": {},
                "source": "ablation",
                "evidence_segment": "",
            }
        classifier = self.emotion_classifier or get_default_emotion_classifier()
        # Agent发言通常是多句长文本；保留最强情绪句作为状态更新证据。
        return classifier.predict(content, segment_aware=True)

    def _update_dynamic_states(self, topic: str, summary: str, content: str, emotion: dict) -> None:
        if not self.enable_latent_states:
            return
        inferred = extract_latent_states(
            self.persona,
            f"议题：{topic}\n资料摘要：{summary}",
            content,
            related_history=[item.get("response", "") for item in self.related_history[:3]],
            use_llm=False,
        )
        for key in ["belief", "goal", "stance", "communication"]:
            self.latent_states[key] = inferred[key]
        self.latent_states["emotion"] = {
            "state": f"{emotion['label']}（{emotion['label_zh']}）" if self.enable_emotion else "未建模",
            "evidence": emotion.get("evidence_segment", content[:100]),
            "confidence": emotion["confidence"],
            "source": emotion["source"],
        }

    def _generate_speech_llm(self, topic: str, summary: str, round_id: int, total_rounds: int, debate_history: list[dict], stage: str) -> tuple[str, int]:
        history_text = "\n".join(f"{item['agent']}：{item['content']}" for item in debate_history[-12:]) or "暂无"
        related = "\n".join(f"- {item.get('response', '')}" for item in self.related_history[:5]) or "无"
        forbidden = "；".join(repeated_openings(debate_history)) or "无"
        stage_goal = {
            "opening": "提出一个此前尚未出现的核心判断，并用具体资料或场景支持",
            "rebuttal": "明确点名回应一条已有观点，指出其遗漏条件，再补充一个新论据或方案",
            "synthesis": "区分已形成的共识与仍未解决的分歧，并提出一个可执行行动",
        }.get(stage, "增加一个此前未出现的信息点")
        base_prompt = (
            f"议题：{topic}\n资料摘要：{summary}\n轮次：{round_id}/{total_rounds}，阶段：{stage}\n\n"
            f"【本轮任务】{stage_goal}\n"
            f"【用户画像】\n{persona_to_text(self.persona)}\n\n"
            f"【相关历史】\n{related}\n\n"
            f"【当前latent states】\n{states_to_text(self.latent_states)}\n\n"
            f"【已有讨论】\n{history_text}\n\n"
            f"【禁止复用的开头】\n{forbidden}\n\n"
            "输出100到180字自然中文发言。必须至少增加一个已有讨论没有出现的新信息点；"
            "不要复述议题背景，不要套用“这个说法有一部分道理”“真正需要追问的是”等固定句式；"
            "不要提及persona、latent states或系统术语。"
        )
        feedback = ""
        best_content = ""
        best_similarity = 1.0
        for attempt in range(1, 3):
            messages = [
                {
                    "role": "system",
                    "content": (
                        "你要模拟一个有鲜明立场的匿名中文社交平台用户参与圆桌辩论。"
                        "新信息和针对性优先于礼貌复述，不得重复其他参与者的表达结构。"
                    ),
                },
                {"role": "user", "content": base_prompt + feedback},
            ]
            content = llm_inference(
                messages,
                provider=self.provider,
                model=self.model,
                temperature=0.75 + (attempt - 1) * 0.15,
                max_tokens=420,
            )
            if not content.strip():
                raise RuntimeError("LLM返回空发言")
            similarity = max_history_similarity(content, debate_history)
            if similarity < best_similarity:
                best_content, best_similarity = content, similarity
            if similarity < 0.48:
                return content, attempt
            feedback = (
                f"\n\n上一次草稿与已有发言的最高相似度为{similarity:.2f}，过高。"
                "请完全更换开头、论证角度和例子后重写，保留角色立场但不要复述旧观点。"
            )
        return best_content, 2

    def _generate_speech_template(self, topic: str, summary: str, round_id: int, total_rounds: int, debate_history: list[dict], stage: str) -> str:
        states = {key: (value.get("state", value) if isinstance(value, dict) else value) for key, value in self.latent_states.items()}
        belief = states.get("belief", "这个议题需要结合具体情况判断")
        value = states.get("value", "现实可行性")
        stance = states.get("stance", "条件判断")
        tone = self._dynamic_emotion_tone(round_id, total_rounds)
        strategy = self.persona.get("debate_strategy", "条件分析")
        evidence = self.persona.get("preferred_evidence", "具体案例")
        phrases = self.persona.get("typical_phrases", []) or ["关键要看实际效果"]
        phrase = phrases[(round_id - 1) % len(phrases)]
        summary_sentences = split_sentences(summary) or [summary]
        source_point = summary_sentences[
            (sum(ord(char) for char in self.agent_id) + round_id - 1) % len(summary_sentences)
        ]
        values = self.persona.get("values", []) or [value]
        focus = values[(round_id - 1) % len(values)]
        related = next(
            (item.get("response", "") for item in self.related_history if item.get("response")),
            "",
        )
        related_point = related[:70] if related else source_point[:70]

        if round_id == 1:
            variants = [
                f"{tone}{phrase}。我的立场是{stance}。资料提到“{source_point[:65]}”，我更关注{focus}：应先用{evidence}检验收益与代价，再决定是否扩大使用。",
                f"{tone}先说结论：{stance}。从{strategy}看，{related_point}。因此不能只讨论能不能用，还要明确适用场景、责任边界和评价标准。",
                f"{tone}我想把讨论落到一个具体问题上：{source_point[:60]}。若以{focus}为判断标准，就应该先回答谁受益、谁承担风险，以及出现问题后如何纠正。",
            ]
            return min(variants, key=lambda item: max_history_similarity(item, debate_history))

        if round_id == total_rounds:
            variants = [
                f"{tone}我能接受的共识是按场景设置边界，而不是给出统一答案。仍未解决的是{focus}如何被衡量。建议下一步用{evidence}做小范围验证，并公开复盘结果。",
                f"{tone}讨论到这里，我保留{stance}。可以推进的行动是先列出允许、限制和禁止的场景，再围绕{focus}设定可检查指标，结果不佳就及时调整。",
                f"{tone}{phrase}。共识在于需要规则，分歧在于规则多严。我的建议是把{source_point[:55]}转化为试点指标，并让受影响者参与评估。",
            ]
            return min(variants, key=lambda item: max_history_similarity(item, debate_history))

        others = [item for item in debate_history if item.get("agent_id") != self.agent_id]
        target = others[-((round_id - 2) % len(others) + 1)] if others else {}
        target_name = target.get("agent", "前面发言者")
        generic_tokens = {
            "真的", "担心", "甚至", "大家", "开心", "想到", "一些", "真实",
            "问题", "讨论", "判断", "需要", "认为", "可以", "应该",
            "用户", "强调", "回应", "理性分析", "风险批判", "幽默吐槽",
            "中立调和", "现实实用", "人文关怀",
        }
        target_tokens = [
            token for token in tokenize(target.get("content", ""))
            if token not in generic_tokens
        ]
        target_point = "、".join(target_tokens[:3]) or "现有方案"
        variants = [
            f"{tone}回应{target_name}关于“{target_point}”的判断：它忽略了{focus}在不同场景下的差异。与其继续争论原则，不如用{evidence}比较两种执行方案的真实结果。",
            f"{tone}{target_name}强调了“{target_point}”，但从{strategy}看，还缺少失败后的责任安排。我的补充是设置退出机制，并公开记录对{focus}的影响。",
            f"{tone}我不同意把“{target_point}”直接当成结论。{phrase}，至少应先区分使用者能力和任务类型，再依据{evidence}决定哪些场景需要限制。",
            f"{tone}换一个反例检验{target_name}的观点：如果“{target_point}”没有带来预期效果，谁负责纠偏？我建议围绕{focus}预设失败标准，而不是事后补规则。",
            f"{tone}这轮我想补充一个被忽略的利益相关者。围绕{focus}，同一方案对教师、学生和管理者的成本并不相同，应分别收集{evidence}后再比较。",
            f"{tone}与其继续抽象争论“{target_point}”，不如设计一个可验证试点：限定场景、记录结果，并以{focus}作为主要评价指标，达不到标准就停止。",
            f"{tone}我赞成先把争议拆成两个问题：什么情况下“{target_point}”有效，什么情况下会伤害{focus}。这两类场景需要不同规则，不能混在一起处理。",
        ]
        return min(variants, key=lambda item: max_history_similarity(item, debate_history))

    def _dynamic_emotion_tone(self, round_id: int, total_rounds: int) -> str:
        if not self.enable_emotion:
            return ""
        emotion = self.latent_states.get("emotion", {})
        state = str(emotion.get("state", emotion) if isinstance(emotion, dict) else emotion)
        style = str(self.persona.get("emotion_style", "")) if round_id == 1 else ""
        combined = state + style
        variant = (sum(ord(char) for char in self.agent_id) + round_id) % 3
        if any(cue in combined for cue in ["fear", "恐惧", "担忧", "害怕"]):
            return ["我仍有担忧：", "风险不能被忽略：", "我更警惕的是："][variant]
        if any(cue in combined for cue in ["angry", "愤怒", "讽刺", "吐槽", "不满"]):
            return ["说得直接一点：", "这就有点离谱了：", "我想泼一盆冷水："][variant]
        if any(cue in combined for cue in ["happy", "愉悦", "积极"]):
            return ["我比较看好这一点：", "积极的一面是：", "我更愿意尝试："][variant]
        if any(cue in combined for cue in ["sad", "悲伤", "共情", "关怀"]):
            return ["别忽略个体处境：", "我更在意人的感受：", "需要多一点共情："][variant]
        if round_id == total_rounds:
            return ["综合来看：", "我愿意保留分歧：", "回到可执行方案："][variant]
        return ""

    def answer_follow_up(self, question: str, topic: str, summary: str, debate_history: list[dict]) -> dict:
        if self.use_llm:
            history_text = "\n".join(f"{item['agent']}：{item['content']}" for item in debate_history[-8:])
            messages = [
                {"role": "system", "content": "你是匿名用户Agent。请依据画像、当前状态与已有讨论直接回答用户追问，80到160字，不提及系统术语。"},
                {"role": "user", "content": f"议题：{topic}\n摘要：{summary}\n画像：{persona_to_text(self.persona)}\n状态：{states_to_text(self.latent_states)}\n已有讨论：{history_text}\n用户追问：{question}"},
            ]
            try:
                content = llm_inference(messages, provider=self.provider, model=self.model, temperature=0.6, max_tokens=360)
            except Exception:
                content = self._follow_up_template(question)
        else:
            content = self._follow_up_template(question)
        emotion = self._predict_emotion(content)
        self._update_dynamic_states(topic, summary, content, emotion)
        self.emotion_trajectory.append({"round": "追问", "stage": "follow_up", "agent": self.role_name, **emotion})
        return {"round": "追问", "agent_id": self.agent_id, "user_id": self.user_id, "agent": self.role_name, "content": content, "reply_to": "用户", "latent_states": deepcopy(self.latent_states), "emotion": emotion, "emotion_prediction": emotion, "related_history": self.related_history[:3], "stage": "follow_up"}

    def _follow_up_template(self, question: str) -> str:
        stance = self.latent_states.get("stance", {}).get("state", "需要结合条件判断")
        value = self.latent_states.get("value", {}).get("state", "现实可行性")
        return f"针对你的追问“{question}”，我的立场仍是{stance}。判断时不能只看口号，还要检查它是否符合{value}，以及真实执行中谁获益、谁承担成本。"
