from src.debate_analyzer import analyze_debate, build_clash_graph, mine_argument


def _speech(agent: str, content: str, reply_to=None) -> dict:
    return {
        "round": 1,
        "agent": agent,
        "agent_id": agent,
        "content": content,
        "reply_to": reply_to,
        "latent_states": {"stance": {"state": "中立"}},
        "emotion": {"label": "neutral"},
    }


def test_missing_reason_is_none_and_not_consensus_text():
    speeches = [
        _speech("A", "我认为应该区分使用场景。"),
        _speech("B", "我认为应该区分使用场景。"),
    ]
    result = analyze_debate({"speeches": speeches, "keywords": ["场景"], "source_chunks": []})
    assert result["arguments"][0]["reason"] is None
    assert "未显式给出完整理由" not in str(result)


def test_evidence_requires_source_reference_and_explicit_citation():
    source_chunks = [{"chunk_id": "S1", "text": "AI辅助学习可以提高资料检索效率。"}]
    topic_related = mine_argument(_speech("A", "AI辅助学习可以提高效率。"), ["AI", "效率"], source_chunks=source_chunks)
    grounded = mine_argument(_speech("A", "根据资料，AI辅助学习可以提高资料检索效率。"), ["AI", "效率"], source_chunks=source_chunks)
    assert topic_related["evidence_type"] == "topic-related"
    assert grounded["evidence_type"] == "source-grounded"
    assert grounded["evidence_refs"][0]["chunk_id"] == "S1"


def test_explicit_reply_builds_targeted_clash_edge():
    first = mine_argument(_speech("A", "我支持合理使用AI，因为它能提高效率。"), ["AI", "效率"])
    second = mine_argument(_speech("B", "我想回应A，但是我反对广泛使用AI。", reply_to="A"), ["AI"])
    edges = build_clash_graph([first, second])
    assert edges[0]["source"] == "B"
    assert edges[0]["target"] == "A"
    assert edges[0]["relation"] == "rebut"
    assert edges[0]["explicit_reply"]
