import caption_text


def test_normalize_caption_text_decodes_entities_and_no_break_spaces():
    assert caption_text.normalize_caption_text("viele andere&nbsp;&nbsp;") == "viele andere"
    assert caption_text.normalize_caption_text("today&amp;#39;s sponsor") == "today's sponsor"
    assert caption_text.normalize_caption_text("a\xa0b  &#x41;") == "a b A"
    assert caption_text.normalize_caption_text("&#0; ok") == "ok"
