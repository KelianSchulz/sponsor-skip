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


def test_gated_prox_after_intro_stops_after_cta_cluster_and_transition():
    snippets = [
        {"text": "this video is sponsored by Acme", "start": 100.0, "duration": 4.0},
        {"text": "product details in the middle", "start": 115.0, "duration": 4.0},
        {"text": "use my code SAVE for 20% off", "start": 125.0, "duration": 4.0},
        {"text": "click the link in the description", "start": 130.0, "duration": 4.0},
        {"text": "normal content right after cta", "start": 145.0, "duration": 4.0},
        {"text": "this video is brought to you by Beta", "start": 300.0, "duration": 4.0},
        {"text": "beta does great things", "start": 310.0, "duration": 4.0},
        {"text": "now let's get back to the video", "start": 320.0, "duration": 4.0},
        {"text": "more normal content after transition", "start": 330.0, "duration": 4.0},
    ]
    hits = keyword_detector.find_anchor_hits(snippets)
    transitions = keyword_detector.find_transition_indices(snippets)
    assert 7 in transitions

    gated = extra_features.compute_extra_features(
        snippets, hits, video_duration=600.0, prox_mode="gated", transition_indices=transitions
    )
    # Inside ad and contiguous CTA cluster (125..134): prox_after_intro stays active.
    assert gated[1][4] > 0.8
    assert gated[3][4] > 0.7
    # After contiguous CTA cluster ends (t=147 > 134): prox_after_intro drops to 0.
    assert gated[4][4] == 0.0
    # Second intro: active before transition (t=312), 0 at and after transition (t=322, 332).
    assert gated[6][4] > 0.8
    assert gated[7][4] == 0.0
    assert gated[8][4] == 0.0

    # prox_mode="off" permanently zeroes prox_after_intro everywhere.
    off = extra_features.compute_extra_features(snippets, hits, video_duration=600.0, prox_mode="off")
    for row in off:
        assert row[4] == 0.0
