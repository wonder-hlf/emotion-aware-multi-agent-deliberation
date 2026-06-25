from .text_preprocess import split_sentences

OPINION_CUES = ["认为", "看法", "关键", "建议", "担心", "风险", "优势", "问题", "支持", "反对", "需要", "不能"]


def extract_opinions(text: str, max_items: int = 3) -> list[str]:
    sentences = split_sentences(text)
    selected = [sentence for sentence in sentences if any(cue in sentence for cue in OPINION_CUES)]
    if not selected and sentences:
        selected = sentences[:1]
    return selected[:max_items]


def extract_agent_opinions(speeches: list[dict]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for speech in speeches:
        result.setdefault(speech["agent"], [])
        for opinion in extract_opinions(speech["content"], max_items=2):
            if opinion not in result[speech["agent"]]:
                result[speech["agent"]].append(opinion)
    return result
