from dataclasses import dataclass, field


@dataclass
class DiscussionMemory:
    speeches: list[dict] = field(default_factory=list)
    analyses: list[dict] = field(default_factory=list)

    def add_speech(self, speech: dict) -> None:
        self.speeches.append(speech)

    def add_analysis(self, analysis: dict) -> None:
        self.analyses.append(analysis)

    def recent_speeches(self, n: int = 4) -> list[dict]:
        return self.speeches[-n:]

    def speeches_by_agent(self, agent_name: str) -> list[dict]:
        return [speech for speech in self.speeches if speech.get("agent") == agent_name]

    def full_text(self) -> str:
        return "\n".join(f"{s['agent']}：{s['content']}" for s in self.speeches)
