from src.state_extractor import STATE_KEYS, generate_topic_states


def test_generate_topic_states_has_six_dimensions():
    persona = {
        "values": ["现实可行性", "个人选择"],
        "communication_style": "先承认问题再讨论边界",
        "emotion_style": "理性克制",
    }
    states = generate_topic_states(
        persona,
        "大学生是否应该使用AI辅助学习",
        "AI能提高效率，也可能带来依赖和学术诚信问题。",
        ["关键还是看具体怎么用，直接代写就越界了。"],
    )
    assert all(key in states for key in STATE_KEYS)
    assert all("state" in states[key] for key in STATE_KEYS)


def test_source_emotion_is_context_not_agent_emotion():
    persona = {"emotion_style": "理性克制", "values": ["公平"]}
    source_emotion = {"label": "angry", "label_zh": "愤怒/不满", "confidence": 0.9}
    states = generate_topic_states(persona, "议题", "资料摘要", source_emotion=source_emotion)
    assert states["emotion"]["state"] == "理性克制"
    assert states["emotion"]["source_context"]["label"] == "angry"
