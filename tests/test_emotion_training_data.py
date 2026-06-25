from train.train_emotion_classifier import deduplicate_rows, exclude_text_overlap


def test_deduplication_removes_conflicting_ties_and_eval_overlap():
    train = [
        {"text": "今天开心", "label": "happy"},
        {"text": "今天 开心", "label": "happy"},
        {"text": "有点意外", "label": "surprise"},
        {"text": "有点意外", "label": "neutral"},
    ]
    deduplicated, stats = deduplicate_rows(train)
    assert deduplicated == [{"text": "今天开心", "label": "happy"}]
    assert stats["conflicting_tie_groups_removed"] == 1
    evaluation = [{"text": "今天开心", "label": "happy"}, {"text": "完全不同", "label": "neutral"}]
    clean_evaluation, overlap = exclude_text_overlap(evaluation, deduplicated)
    assert clean_evaluation == [{"text": "完全不同", "label": "neutral"}]
    assert overlap["overlap_rows_removed"] == 1
