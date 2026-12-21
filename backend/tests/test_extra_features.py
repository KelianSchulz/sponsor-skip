import pytest

import extra_features
import keyword_detector


def test_compute_extra_features_position_anchors_and_chapters():
    snippets = [
        {"text": "welcome to the show", "start": 0.0, "duration": 4.0},
        {"text": "today's video sponsor is Acme", "start": 100.0, "duration": 4.0},
        {"text": "great product story in the middle", "start": 130.0, "duration": 4.0},
        {"text": "use my code SAVE for 20% off", "start": 160.0, "duration": 4.0},
        {"text": "thanks for watching subscribe", "start": 960.0, "duration": 4.0},
    ]
    chapters = [
        {"title": "Intro", "start": 0.0, "end": 100.0},
        {"title": "Sponsor", "start": 100.0, "end": 170.0},
        {"title": "Topic", "start": 170.0, "end": 1000.0},
    ]
    hits = keyword_detector.find_anchor_hits(snippets)
    rows = extra_features.compute_extra_features(snippets, hits, chapters=chapters, video_duration=1000.0)

    assert len(rows) == 5
    # Middle snippet (t=132): early (<0.25), between intro and cta, inside sponsor chapter.
    mid = rows[2]
    assert mid[0] == pytest.approx(0.132)
    assert mid[1] == 1.0  # pos_early
    assert mid[2] == 0.0  # pos_mid
    assert mid[3] == 0.0  # pos_late_end
    assert mid[4] > 0.7  # prox_after_intro
    assert mid[5] > 0.7  # prox_before_cta
    assert mid[6] == 1.0  # between_intro_and_cta
    assert mid[7] == 1.0  # in_sponsor_chapter

    # Outro snippet (t=962): pos_late_end == 1.0, outside sponsor chapter.
    assert rows[4][3] == 1.0
    assert rows[4][7] == 0.0

    # Causal mode zeroes backward intro features (prox_after_intro and between_intro_and_cta).
    causal_rows = extra_features.compute_extra_features(snippets, hits, chapters=chapters, video_duration=1000.0, causal=True)
    assert causal_rows[2][4] == 0.0
    assert causal_rows[2][6] == 0.0
    assert causal_rows[2][5] > 0.7
