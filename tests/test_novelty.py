from src.novelty import max_history_similarity, token_jaccard


def test_token_jaccard_detects_repetition():
    assert token_jaccard("需要明确规则和责任边界", "需要明确规则和责任边界") == 1.0
    assert token_jaccard("关注学习效率", "讨论制度风险") < 0.5


def test_max_history_similarity_uses_previous_speeches():
    history = [
        {"content": "应该明确规则和责任边界"},
        {"content": "可以先小范围试点"},
    ]
    assert max_history_similarity("应该明确规则和责任边界", history) == 1.0
