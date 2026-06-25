from __future__ import annotations

from .debate_agent import PersonaDebateAgent
from .keyword_extractor import extract_keywords
from .summarizer import summarize_text
from .emotion_classifier import EmotionClassifier, get_default_emotion_classifier
from .novelty import max_history_similarity
from .text_preprocess import split_sentences


class DebateManager:
    def __init__(self, agents: list[PersonaDebateAgent], rounds: int = 3, emotion_classifier: EmotionClassifier | None = None):
        self.agents = agents
        self.rounds = rounds
        self.emotion_classifier = emotion_classifier or get_default_emotion_classifier()
        for agent in self.agents:
            agent.emotion_classifier = self.emotion_classifier
        self.debate_history: list[dict] = []
        self.topic = ""
        self.summary = ""

    def run(self, topic: str, source_text: str) -> dict:
        self.debate_history = []
        self.topic = topic
        summary = summarize_text(source_text, max_sentences=3)
        self.summary = summary
        emotion_enabled = any(agent.enable_emotion for agent in self.agents)
        source_emotion = self.emotion_classifier.predict(summary) if emotion_enabled else {
            "label": "neutral",
            "label_zh": "未使用情绪分类器",
            "confidence": 0.0,
            "scores": {},
            "source": "ablation",
            "evidence_segment": "",
        }
        keywords = extract_keywords(source_text, top_k=10)
        for agent in self.agents:
            agent.prepare_for_topic(topic, summary, source_emotion=source_emotion)

        for round_id in range(1, self.rounds + 1):
            stage = "opening" if round_id == 1 else ("synthesis" if round_id == self.rounds else "rebuttal")
            for agent in self.agents:
                speech = agent.generate_speech(topic, summary, round_id, self.rounds, self.debate_history, stage=stage)
                speech["max_previous_similarity"] = round(
                    max_history_similarity(speech["content"], self.debate_history), 4
                )
                self.debate_history.append(speech)

        return {
            "topic": topic,
            "source_text": source_text,
            "summary": summary,
            "keywords": keywords,
            "source_emotion": source_emotion,
            "source_chunks": [
                {"chunk_id": f"S{index}", "text": sentence}
                for index, sentence in enumerate(split_sentences(source_text), start=1)
            ],
            "agents": [
                {
                    key: value for key, value in agent.__dict__.items()
                    if key != "emotion_classifier"
                }
                for agent in self.agents
            ],
            "speeches": self.debate_history,
            "emotion_trajectories": {
                agent.role_name: agent.emotion_trajectory for agent in self.agents
            },
        }

    def follow_up(self, question: str, target_agent_id: str | None = None) -> list[dict]:
        selected = [agent for agent in self.agents if target_agent_id in {None, "ALL", agent.agent_id, agent.role_name}]
        responses = []
        for agent in selected:
            speech = agent.answer_follow_up(question, self.topic, self.summary, self.debate_history)
            self.debate_history.append(speech)
            responses.append(speech)
        return responses
