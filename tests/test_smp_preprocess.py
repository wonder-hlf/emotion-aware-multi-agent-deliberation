from src.smp_preprocess import LABEL2ID, build_processed_dataset, clean_weibo_text


def test_clean_weibo_text_preserves_topic_and_emoji_token():
    cleaned = clean_weibo_text("@用户 #武汉加油# http://example.com [心]！！！")
    assert "@" not in cleaned
    assert "http" not in cleaned
    assert "武汉加油" in cleaned
    assert "[心]" in cleaned


def test_build_smp_dataset_from_txt(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text('[{"id":1,"content":"今天很开心[心]","label":"happy"}]', encoding="utf-8")
    rows, stats = build_processed_dataset([str(path)], "train")
    assert rows[0]["label_id"] == LABEL2ID["happy"]
    assert stats["sample_count"] == 1
