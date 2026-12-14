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
