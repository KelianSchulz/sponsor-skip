import segment_merging


def make_snippet(start, duration=4.0):
    return {"text": "", "start": start, "duration": duration}


def test_empty_list_gives_no_clusters():
    assert segment_merging.group_snippets_into_clusters([], 10) == []


def test_gap_up_to_limit_stays_in_one_cluster():
    # First snippet ends at 4 s, second starts at 14 s: gap of exactly 10 s.
    snippets = [make_snippet(0.0), make_snippet(14.0)]

    clusters = segment_merging.group_snippets_into_clusters(snippets, 10)

    assert len(clusters) == 1


def test_gap_above_limit_starts_new_cluster():
    snippets = [make_snippet(0.0), make_snippet(14.5)]

    clusters = segment_merging.group_snippets_into_clusters(snippets, 10)

    assert len(clusters) == 2


def test_overlapping_snippets_stay_in_one_cluster():
    # Auto-generated captions overlap: the gap is negative.
    snippets = [make_snippet(0.0), make_snippet(2.0)]

    clusters = segment_merging.group_snippets_into_clusters(snippets, 0)

    assert len(clusters) == 1


def test_cluster_to_segment_uses_first_start_and_last_end():
    cluster = [make_snippet(10.0), make_snippet(15.0, duration=3.0)]

    assert segment_merging.cluster_to_segment(cluster) == {"start": 10.0, "end": 18.0}


def test_segments_from_probabilities_keeps_long_blocks_only():
    snippets = []
    for start in [0.0, 4.0, 8.0, 50.0]:
        snippets.append({"text": "x", "start": start, "duration": 4.0})
    # Rows like predict_proba: [no sponsor, sponsor].
    probabilities = [[0.1, 0.9], [0.2, 0.8], [0.4, 0.6], [0.1, 0.9]]

    segments = segment_merging.segments_from_probabilities(
        snippets, probabilities, threshold=0.5, max_gap_seconds=10, min_segment_seconds=10
    )

    # 0–12 s is one block; the single hit at 50 s (4 s long) is too short.
    assert segments == [{"start": 0.0, "end": 12.0}]


def test_segments_from_probabilities_respects_threshold():
    snippets = [{"text": "x", "start": 0.0, "duration": 20.0}]

    segments = segment_merging.segments_from_probabilities(
        snippets, [[0.6, 0.4]], threshold=0.5, max_gap_seconds=10, min_segment_seconds=10
    )

    assert segments == []


def test_segments_from_probabilities_caps_long_snippet_duration():
    # A 60 s trailing caption duration (silence/music pause) must be capped to 4 s.
    snippets = [
        {"text": "a", "start": 10.0, "duration": 4.0},
        {"text": "b", "start": 14.0, "duration": 4.0},
        {"text": "c", "start": 18.0, "duration": 60.0},
    ]
    probs = [[0.1, 0.9], [0.1, 0.9], [0.1, 0.9]]

    segments = segment_merging.segments_from_probabilities(
        snippets, probs, threshold=0.5, max_gap_seconds=10, min_segment_seconds=10
    )

    assert segments == [{"start": 10.0, "end": 22.0}]


def test_segments_from_probabilities_trims_right_edge_causally():
    snippets = [
        {"text": "s1", "start": 0.0, "duration": 4.0},
        {"text": "s2", "start": 4.0, "duration": 4.0},
        {"text": "s3", "start": 8.0, "duration": 4.0},
        {"text": "real content", "start": 12.0, "duration": 4.0},
    ]
    # All 4 snippets passed symmetric context threshold, but index 3 fails causal right check.
    probs = [[0.1, 0.9], [0.1, 0.9], [0.1, 0.9], [0.4, 0.6]]

    def right_score(index):
        return 0.1 if index == 3 else 0.8

    segments = segment_merging.segments_from_probabilities(
        snippets,
        probs,
        threshold=0.5,
        max_gap_seconds=10,
        min_segment_seconds=10,
        end_offset_seconds=2,
        right_edge_score_fn=right_score,
        right_trim_threshold=0.3,
        right_trim_max_steps=2,
    )

    # Trimmed index 3 -> last kept snippet is index 2 (end 12.0) minus 2 s offset = 10.0.
    assert segments == [{"start": 0.0, "end": 10.0}]
