import re
from collections import Counter

try:
    import jieba
except ImportError:  # pragma: no cover - fallback for minimal environments
    jieba = None


DEFAULT_STOPWORDS = {
    "的", "了", "和", "是", "在", "也", "有", "与", "及", "或", "一个", "一种",
    "需要", "可以", "可能", "进行", "对于", "这个", "这些", "以及", "同时", "但",
    "而", "并", "等", "中", "对", "为", "更", "被", "将", "从", "让", "使",
}


def clean_text(text: str, keep_emoji_tokens: bool = True) -> str:
    text = str(text or "")
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"//@[^:：\s]+[:：]?", "", text)
    text = re.sub(r"@[^\s:：]+", "", text)
    text = re.sub(r"#([^#]+)#", r"\1", text)
    if not keep_emoji_tokens:
        text = re.sub(r"\[[^\[\]]{1,12}\]", "", text)
    text = re.sub(r"([!?！？。])\1{2,}", r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"[“”]", "\"", text)
    text = re.sub(r"[‘’]", "'", text)
    return text


def split_sentences(text: str) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    parts = re.split(r"(?<=[。！？!?；;])\s*", text)
    return [part.strip() for part in parts if part.strip()]


def tokenize(text: str, stopwords: set[str] | None = None) -> list[str]:
    stopwords = stopwords or DEFAULT_STOPWORDS
    text = clean_text(text)
    if jieba is not None:
        raw_tokens = jieba.lcut(text)
    else:
        raw_tokens = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]+", text)

    tokens = []
    for token in raw_tokens:
        token = token.strip().lower()
        if not token or token in stopwords:
            continue
        if re.fullmatch(r"[\W_]+", token):
            continue
        if len(token) == 1 and not re.match(r"[A-Za-z0-9]", token):
            continue
        tokens.append(token)
    return tokens


def word_frequencies(text: str, top_k: int = 20) -> list[tuple[str, int]]:
    return Counter(tokenize(text)).most_common(top_k)


def chunk_text(text: str, max_chars: int = 1200) -> list[str]:
    """Split long input by sentence boundaries while keeping chunks bounded."""
    sentences = split_sentences(text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(sentence[index : index + max_chars] for index in range(0, len(sentence), max_chars))
        elif len(current) + len(sentence) <= max_chars:
            current += sentence
        else:
            chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks
