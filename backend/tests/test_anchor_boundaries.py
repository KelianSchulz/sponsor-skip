import anchor_boundaries
import keyword_detector


def snippet(text, start, duration=3.0):
    return {"text": text, "start": start, "duration": duration}


def influencer_video_snippets():
    """Shaped like 1RsKsEpUH3c: ad-like topic talk, the announcement, a story, the CTA."""
    snippets = []
    for second in range(50, 108, 3):
        snippets.append(snippet("influencers turn their whole life into content", second))
    snippets.append(snippet("which brings me to", 110.0))
    snippets.append(snippet("today's video sponsor, Journey Print.", 112.1))
    for second in range(116, 170, 3):
        snippets.append(snippet("the moment at a festival in the rain", second))
    snippets.append(snippet("use my code Daisy20 because", 174.6))
    snippets.append(snippet("you'll get a 20%discount with it", 176.9))
    snippets.append(snippet("now let's get back to those who share everything", 183.8))
    return snippets


def test_segment_starting_long_before_the_intro_is_cut_and_extended_to_the_cta():
    snippets = influencer_video_snippets()
    hits = keyword_detector.find_anchor_hits(snippets)
    # The classifier output of v6: 51-113 (ends at the announcement).
    segments = anchor_boundaries.adjust_segments_with_anchors(snippets, [{"start": 51.0, "end": 113.0}], hits)
    assert len(segments) == 1
    assert segments[0]["start"] == 110.1  # intro snippet at 112.1 minus 2 s padding
    assert 175.0 <= segments[0]["end"] <= 180.0  # end of the CTA snippet minus 1 s


def test_missed_intro_cta_pair_is_added_and_lone_segments_stay_unchanged():
    snippets = influencer_video_snippets()
    hits = keyword_detector.find_anchor_hits(snippets)
    unrelated = {"start": 1000.0, "end": 1030.0}
    segments = anchor_boundaries.adjust_segments_with_anchors(snippets, [unrelated], hits)
    assert segments[0]["start"] == 110.1
    assert segments[-1] == unrelated


def test_segment_ending_long_after_the_intro_is_not_extended():
    snippets = influencer_video_snippets()
    hits = keyword_detector.find_anchor_hits(snippets)
    segments = anchor_boundaries.adjust_segments_with_anchors(snippets, [{"start": 108.0, "end": 160.0}], hits)
    # Ends 48 s after the intro: the classifier saw the ad body, keep its end.
    assert segments == [{"start": 108.0, "end": 160.0}]


def test_cta_too_far_after_the_intro_is_ignored():
    snippets = [snippet("this video is sponsored by Acme", 100.0), snippet("use code SAVE", 400.0)]
    hits = keyword_detector.find_anchor_hits(snippets)
    assert anchor_boundaries.adjust_segments_with_anchors(snippets, [], hits) == []


def test_cap_segments_after_cta_and_early_sponsor_guards():
    snippets = [
        snippet("this video is brought to you by Acme", 1.0, 3.0),
        snippet("check out the link in the description", 11.0, 3.0),
        snippet("welcome back to the channel everyone", 16.0, 3.0),
        snippet("today we test something cool", 20.0, 3.0),
        snippet("this video is sponsored by Beta", 200.0, 3.0),
        snippet("use code BETA for 10% off", 230.0, 3.0),
        snippet("normal content continues here", 245.0, 3.0),
    ]
    hits = keyword_detector.find_anchor_hits(snippets)
    transitions = keyword_detector.find_transition_indices(snippets)
    raw = [{"start": 0.0, "end": 35.0}, {"start": 198.0, "end": 260.0}]

    capped = anchor_boundaries.cap_segments_after_cta(
        snippets,
        raw,
        hits,
        max_after_cta_seconds=5.0,
        max_after_cta_early_seconds=2.0,
        transition_indices=transitions,
        transition_cut="early",
    )
    assert len(capped) == 2
    # Early segment capped at last_cta_end (14.0) + 2.0 = 16.0 (also transition at 16.0).
    assert capped[0] == {"start": 0.0, "end": 16.0}
    # Mid-roll segment capped at last_cta_end (233.0) + 5.0 = 238.0.
    assert capped[1] == {"start": 198.0, "end": 238.0}


def test_early_pause_cut_trims_music_bumper_without_cutting_before_later_cta():
    # Early ad (0..12 s) followed by [Music] bumper and host intro at 18 s (no CTA): cut at 12 s.
    snippets_no_cta = [
        snippet("this video is brought to you by Acme", 0.0, 4.0),
        snippet("great service for everyone", 8.0, 4.0),
        snippet("[Music]", 13.0, 4.0),
        snippet("hi everyone today we build a desk", 18.0, 4.0),
    ]
    capped_early = anchor_boundaries.cap_segments_after_cta(
        snippets_no_cta,
        [{"start": 0.0, "end": 30.0}],
        keyword_detector.find_anchor_hits(snippets_no_cta),
        max_after_cta_seconds=5.0,
        early_pause_cut_seconds=4.5,
    )
    assert capped_early == [{"start": 0.0, "end": 12.0}]

    # Early long ad (0..50 s) with a pause at 14..20 s BUT a closing CTA at 42 s: must NOT cut at 14 s.
    snippets_later_cta = [
        snippet("this video is brought to you by Acme", 0.0, 4.0),
        snippet("quick story part one", 10.0, 4.0),
        snippet("[Music]", 15.0, 4.0),
        snippet("use my code SAVE for 20% off", 42.0, 4.0),
        snippet("normal video starts now", 50.0, 4.0),
    ]
    capped_long = anchor_boundaries.cap_segments_after_cta(
        snippets_later_cta,
        [{"start": 0.0, "end": 65.0}],
        keyword_detector.find_anchor_hits(snippets_later_cta),
        max_after_cta_seconds=4.0,
        max_after_cta_early_seconds=2.0,
        early_pause_cut_seconds=4.5,
    )
    assert capped_long == [{"start": 0.0, "end": 48.0}]
