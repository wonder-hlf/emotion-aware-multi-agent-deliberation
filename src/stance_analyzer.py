SUPPORT_CUES = ["我支持", "我赞成", "值得推广", "应该推广", "有必要", "总体支持", "利大于弊"]
OPPOSE_CUES = ["我反对", "我不支持", "不赞成", "不应该", "不能接受", "没有必要", "弊大于利"]
CONDITIONAL_CUES = ["但", "不过", "前提", "条件", "边界", "分场景", "有限度", "不能简单", "取决于", "需要区分"]


def normalize_stance(value: str, fallback: str = "中立") -> str:
    text = str(value or "")
    if "谨慎支持" in text or "条件支持" in text:
        return "谨慎支持"
    if any(cue in text for cue in ["条件", "中立", "平衡", "谨慎", "审慎", "分场景"]):
        return "条件/中立"
    if any(cue in text for cue in ["反对", "质疑", "不赞成"]):
        return "反对"
    if any(cue in text for cue in ["支持", "赞成"]):
        return "支持"
    return fallback


def classify_stance(text: str, fallback: str = "中立") -> str:
    support = any(cue in text for cue in SUPPORT_CUES)
    oppose = any(cue in text for cue in OPPOSE_CUES)
    conditional = any(cue in text for cue in CONDITIONAL_CUES)
    if support and oppose:
        return "条件/中立"
    if support:
        return "谨慎支持" if conditional else "支持"
    if oppose:
        return "反对"
    return normalize_stance(fallback)
