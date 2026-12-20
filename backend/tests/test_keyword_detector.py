import keyword_detector


def make_snippet(text, start, duration=4.0):
    return {"text": text, "start": start, "duration": duration}


def test_method_name_contains_version():
    assert keyword_detector.METHOD_NAME == "keyword-v" + str(keyword_detector.DETECTOR_VERSION)


def test_two_close_hits_become_one_segment():
    snippets = [
        make_snippet("welcome back to the channel", 0.0),
        make_snippet("this video is sponsored by Acme", 60.0),
        make_snippet("they make great products", 64.0),
        make_snippet("use code SKIP for 20% off", 90.0),
        make_snippet("anyway, back to the topic", 120.0),
    ]

    segments = keyword_detector.detect_segments(snippets)

    # Intro (60 - 5 = 55) bridged to CTA (90 + 4 = 94) minus 1 s CTA end offset = 93.
    assert segments == [{"start": 55.0, "end": 93.0}]


def test_single_cta_hit_extends_backward_without_trailing_overshoot():
    snippets = [
        make_snippet("intro", 0.0),
        make_snippet("check the link in the description", 300.0),
    ]

    # Standalone CTA sits at the ad end: pad 25 s backward (275), end at 300 + 4 - 1 = 303.
    assert keyword_detector.detect_segments(snippets) == [{"start": 275.0, "end": 303.0}]


def test_padding_does_not_start_before_the_video():
    snippets = [make_snippet("sponsored by Acme", 2.0)]

    # Intro-only cluster: start clamped to 0, end at 2 + 4 + 12 = 18.
    assert keyword_detector.detect_segments(snippets) == [{"start": 0.0, "end": 18.0}]


def test_hits_far_apart_are_not_merged():
    # 486 s apart, far more than LONG_GAP_TO_CTA_SECONDS: two separate segments.
    snippets = [
        make_snippet("sponsored by Acme", 10.0),
        make_snippet("use code ACME", 500.0),
    ]

    assert keyword_detector.detect_segments(snippets) == [
        {"start": 5.0, "end": 26.0},
        {"start": 475.0, "end": 503.0},
    ]


def test_two_separate_sponsor_blocks():
    snippets = [
        make_snippet("sponsored by Acme", 10.0),
        make_snippet("promo code ACME", 20.0),
        make_snippet("normal content", 200.0),
        make_snippet("dieses Video wird gesponsert von Beta", 600.0),
        make_snippet("mit dem Rabattcode BETA", 610.0),
    ]

    segments = keyword_detector.detect_segments(snippets)

    assert segments == [
        {"start": 5.0, "end": 23.0},
        {"start": 595.0, "end": 613.0},
    ]


def test_keywords_are_case_insensitive():
    snippets = [
        make_snippet("SPONSORED BY ACME", 10.0),
        make_snippet("Use Code ACME", 20.0),
    ]

    assert keyword_detector.detect_segments(snippets) == [{"start": 5.0, "end": 23.0}]


def test_empty_transcript():
    assert keyword_detector.detect_segments([]) == []


def test_german_sponsor_read_is_detected():
    snippets = [
        make_snippet("heute schauen wir uns den motor an", 0.0),
        make_snippet("dieses video wird unterstützt von acme", 60.0),
        make_snippet("mit dem code acme bekommt ihr zehn prozent rabatt", 70.0),
        make_snippet("so, zurück zum motor", 120.0),
    ]

    assert keyword_detector.detect_segments(snippets) == [{"start": 55.0, "end": 73.0}]


def test_negations_and_substrings_do_not_trigger():
    assert not keyword_detector.snippet_contains_keyword("this video is not sponsored by anyone")
    assert not keyword_detector.snippet_contains_keyword("das ist nicht gesponsert und kein Sponsor")
    assert not keyword_detector.snippet_contains_keyword("ein Bewerbungsgespräch bei Northvolt")
    assert not keyword_detector.snippet_contains_keyword("akademischen Discounter der mir")


def test_long_duration_cta_is_capped_and_explicit_stop_prevents_merging():
    snippets = [
        make_snippet("unser heutiger Sponsor", 66.0, duration=5.0),
        make_snippet("60 Prozent Rabatt auf incogni.com/ct3003. Werbung Ende.", 118.0, duration=11.0),
        make_snippet("ein weiteres Wort Werbung im Hauptteil", 130.0, duration=4.0),
    ]

    # 118 + min(11, 4) - 1 = 121.0; "Werbung Ende" stops merging the hit at 130 s.
    assert keyword_detector.detect_segments(snippets) == [
        {"start": 61.0, "end": 121.0},
        {"start": 125.0, "end": 138.0},
    ]


def test_new_german_phrases_are_keywords():
    assert keyword_detector.snippet_contains_keyword("in Kooperation mit Acme")
    assert keyword_detector.snippet_contains_keyword("unser Werbepartner heute")
    assert keyword_detector.snippet_contains_keyword("Link in der Videobeschreibung")


def test_spoken_german_sponsor_phrases_are_keywords():
    # Wording from a real German sponsor read that the list missed before (keyword-v2).
    assert keyword_detector.snippet_contains_keyword("mit meinem Code Kaisersleep")
    assert keyword_detector.snippet_contains_keyword("Link ist in der Beschreibung")
    assert keyword_detector.snippet_contains_keyword("Dankeschön an Emma fürs Sponsern")
    assert keyword_detector.snippet_contains_keyword("dieses Video wird gesponsert von")


def test_v4_english_phrases_are_keywords():
    assert keyword_detector.snippet_contains_keyword("a big thank you to Acme")
    assert keyword_detector.snippet_contains_keyword("go to acme.com/skip")
    assert keyword_detector.snippet_contains_keyword("Sign up today")


def test_normalize_text_removes_punctuation_but_keeps_urls_and_percent():
    assert keyword_detector.normalize_text("Today’s video SPONSOR, Journey Print.") == "today's video sponsor journey print"
    assert keyword_detector.normalize_text("get 20%discount at incogni.com/ct3003!") == "get 20 % discount at incogni.com/ct3003"


def test_phrase_broken_across_two_caption_lines_counts_for_the_line_it_starts_in():
    snippets = [
        {"text": "klickt dafür auf den Link in meiner", "start": 179.8, "duration": 3.2},
        {"text": "Beschreibung und beeilt euch", "start": 181.1, "duration": 4.1},
    ]
    hits = keyword_detector.find_anchor_hits(snippets)
    assert hits == [(0, "cta")]


def test_v7_german_anchor_patterns():
    assert keyword_detector.classify_keyword_snippet("was mich zum heutigen Sponsor des Videos bringt") == "intro"
    assert keyword_detector.classify_keyword_snippet("benutzt dafür meinen Code Desi 20") == "cta"
    assert keyword_detector.classify_keyword_snippet("denn damit bekommt ihr 20% Rabatt") == "cta"
    assert keyword_detector.classify_keyword_snippet("ein Bewerbungsgespräch bei Northvolt") is None


def test_negation_on_the_previous_line_blocks_the_hit():
    snippets = [
        {"text": "this video is not", "start": 10.0, "duration": 2.0},
        {"text": "sponsored by anyone", "start": 12.0, "duration": 2.0},
    ]
    assert keyword_detector.find_anchor_hits(snippets) == []
