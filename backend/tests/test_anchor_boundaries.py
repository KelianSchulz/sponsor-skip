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
