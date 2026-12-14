import random

import collect_dataset


def make_raw_segment(start, end, category="sponsor", action_type="skip", votes=0):
    # Same shape as one entry of SponsorBlock's "segments" list (only the fields we use).
    return {
        "category": category,
        "actionType": action_type,
        "votes": votes,
        "segment": [start, end],
    }


def test_filter_keeps_sponsor_skip_segments():
    raw_segments = [make_raw_segment(10.0, 50.0)]

    assert collect_dataset.filter_sponsor_segments(raw_segments) == [{"start": 10.0, "end": 50.0}]


def test_filter_drops_other_categories_actions_and_downvoted():
    raw_segments = [
        make_raw_segment(0.0, 5.0, category="selfpromo"),
        make_raw_segment(5.0, 10.0, action_type="mute"),
        make_raw_segment(10.0, 20.0, votes=-1),
    ]

    assert collect_dataset.filter_sponsor_segments(raw_segments) == []


def test_filter_drops_segments_shorter_than_minimum():
    raw_segments = [
        make_raw_segment(39.5, 44.1),  # 4.6 s, like the intro-music case we found
        make_raw_segment(100.0, 110.0),  # exactly 10 s is kept
    ]

    assert collect_dataset.filter_sponsor_segments(raw_segments) == [{"start": 100.0, "end": 110.0}]


def test_snippet_with_middle_inside_segment_is_sponsor():
    snippets = [{"text": "use code SKIP", "start": 12.0, "duration": 4.0}]
    segments = [{"start": 10.0, "end": 50.0}]

    labelled = collect_dataset.label_snippets(snippets, segments)

    assert labelled[0]["is_sponsor"] is True


def test_snippet_only_touching_segment_start_is_not_sponsor():
    # Snippet runs 7–11 s, middle at 9 s: before the segment starts at 10 s.
    snippets = [{"text": "and now", "start": 7.0, "duration": 4.0}]
    segments = [{"start": 10.0, "end": 50.0}]

    labelled = collect_dataset.label_snippets(snippets, segments)

    assert labelled[0]["is_sponsor"] is False


def test_snippet_with_middle_exactly_at_segment_end_is_not_sponsor():
    # Middle at 50 s, segment ends at 50 s: the end is exclusive.
    snippets = [{"text": "back to the video", "start": 48.0, "duration": 4.0}]
    segments = [{"start": 10.0, "end": 50.0}]

    labelled = collect_dataset.label_snippets(snippets, segments)

    assert labelled[0]["is_sponsor"] is False


def test_label_snippets_does_not_change_input():
    snippets = [{"text": "hello", "start": 0.0, "duration": 2.0}]

    collect_dataset.label_snippets(snippets, [])

    assert "is_sponsor" not in snippets[0]


def test_random_hash_prefix_is_four_hex_characters_and_reproducible():
    first = collect_dataset.random_hash_prefix(random.Random(1))
    second = collect_dataset.random_hash_prefix(random.Random(1))

    assert len(first) == 4
    assert int(first, 16) >= 0
    assert first == second
