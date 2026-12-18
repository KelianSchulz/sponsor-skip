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

    # Start of the first hit (60) to end of the last hit (90 + 4).
    assert segments == [{"start": 60.0, "end": 94.0}]


def test_single_hit_is_ignored():
    snippets = [
        make_snippet("intro", 0.0),
        make_snippet("check the link in the description", 300.0),
    ]

    assert keyword_detector.detect_segments(snippets) == []


def test_hits_far_apart_are_not_merged():
    # Each hit is alone in its cluster, so neither reaches MIN_HITS.
    snippets = [
        make_snippet("sponsored by Acme", 10.0),
        make_snippet("use code ACME", 500.0),
    ]

    assert keyword_detector.detect_segments(snippets) == []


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
        {"start": 10.0, "end": 24.0},
        {"start": 600.0, "end": 614.0},
    ]


def test_keywords_are_case_insensitive():
    snippets = [
        make_snippet("SPONSORED BY ACME", 10.0),
        make_snippet("Use Code ACME", 20.0),
    ]

    assert keyword_detector.detect_segments(snippets) == [{"start": 10.0, "end": 24.0}]


def test_empty_transcript():
    assert keyword_detector.detect_segments([]) == []


def test_german_sponsor_read_is_detected():
    snippets = [
        make_snippet("heute schauen wir uns den motor an", 0.0),
        make_snippet("dieses video wird unterstützt von acme", 60.0),
        make_snippet("mit dem code acme bekommt ihr zehn prozent rabatt", 70.0),
        make_snippet("so, zurück zum motor", 120.0),
    ]

    assert keyword_detector.detect_segments(snippets) == [{"start": 60.0, "end": 74.0}]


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
