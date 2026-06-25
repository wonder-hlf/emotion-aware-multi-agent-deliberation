from src.retrieval import retrieve_related_history


def test_retrieve_related_history_returns_ranked_items():
    history = [
        {"context": "AI学习", "response": "AI可以辅助梳理思路，但不能代写作业。"},
        {"context": "校园外卖", "response": "外卖进校园要考虑交通安全和垃圾处理。"},
    ]
    result = retrieve_related_history("人工智能辅助学习", history, top_k=1)
    assert len(result) == 1
    assert "similarity" in result[0]
