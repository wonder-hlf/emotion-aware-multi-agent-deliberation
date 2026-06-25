from src.text_preprocess import chunk_text, clean_text, split_sentences, tokenize


def test_clean_weibo_noise_and_preserve_topic_emoji():
    text = clean_text("@用户 #校园外卖# https://example.com [心]！！！！")
    assert "@" not in text
    assert "http" not in text
    assert "校园外卖" in text
    assert "[心]" in text


def test_empty_text_and_sentence_split():
    assert clean_text("") == ""
    assert tokenize("") == []
    assert split_sentences("第一句。第二句！") == ["第一句。", "第二句！"]


def test_chunk_text_bounds_long_input():
    chunks = chunk_text("这是第一句。" * 100, max_chars=80)
    assert len(chunks) > 1
    assert all(len(chunk) <= 80 for chunk in chunks)
