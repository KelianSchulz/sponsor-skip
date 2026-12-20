"""Turn individual sponsor snippets into sponsor segments. Shared by all detectors."""

# Cap trailing snippet duration so silence/music gaps in captions (sometimes 30–190 s)
# never drag a detected segment end far into real video content.
MAX_SNIPPET_DURATION_SECONDS = 4.0


def capped_snippet_end(snippet, max_duration_seconds=MAX_SNIPPET_DURATION_SECONDS):
    """Return snippet end time, optionally capping snippet duration to max_duration_seconds."""
    duration = snippet["duration"]
    if max_duration_seconds is not None and duration > max_duration_seconds:
        duration = max_duration_seconds
    return snippet["start"] + duration


def group_snippets_into_clusters(snippets, max_gap_seconds, max_duration_seconds=None):
    """Group snippets that are close in time. Expects snippets sorted by start time.

    Two snippets belong to the same cluster when the next one starts at most
    max_gap_seconds after the previous one ended.
    """
    clusters = []
    current_cluster = []

    for snippet in snippets:
        if len(current_cluster) == 0:
            current_cluster.append(snippet)
            continue

        previous_snippet = current_cluster[-1]
        previous_snippet_end = capped_snippet_end(previous_snippet, max_duration_seconds)
        # Can be negative: auto-generated captions overlap in time.
        gap = snippet["start"] - previous_snippet_end

        if gap <= max_gap_seconds:
            current_cluster.append(snippet)
        else:
            clusters.append(current_cluster)
            current_cluster = [snippet]

    if len(current_cluster) > 0:
        clusters.append(current_cluster)

    return clusters


def group_indices_into_clusters(snippets, indices, max_gap_seconds, max_duration_seconds=MAX_SNIPPET_DURATION_SECONDS):
    """Group snippet indices into time-based clusters (same rule as group_snippets_into_clusters)."""
    clusters = []
    current_cluster = []

    for index in indices:
        if len(current_cluster) == 0:
            current_cluster.append(index)
            continue

        previous_snippet = snippets[current_cluster[-1]]
        previous_snippet_end = capped_snippet_end(previous_snippet, max_duration_seconds)
        gap = snippets[index]["start"] - previous_snippet_end

        if gap <= max_gap_seconds:
            current_cluster.append(index)
        else:
            clusters.append(current_cluster)
            current_cluster = [index]

    if len(current_cluster) > 0:
        clusters.append(current_cluster)

    return clusters


def cluster_to_segment(cluster, max_duration_seconds=None):
    """Return {"start", "end"} from the first snippet's start to the last snippet's end."""
    first_snippet = cluster[0]
    last_snippet = cluster[-1]
    return {
        "start": first_snippet["start"],
        "end": capped_snippet_end(last_snippet, max_duration_seconds),
    }


def segments_from_probabilities(
    snippets,
    probabilities,
    threshold,
    max_gap_seconds,
    min_segment_seconds,
    end_offset_seconds=0,
    max_snippet_duration=MAX_SNIPPET_DURATION_SECONDS,
    right_edge_score_fn=None,
    right_trim_threshold=0.0,
    right_trim_max_steps=2,
):
    """Turn per-snippet classifier output into {"start", "end"} segments.

    probabilities is what predict_proba returns: one row per snippet,
    [probability "no sponsor", probability "sponsor"]. Shared by the ml and the
    embed detector, so both build segments in exactly the same way and a
    comparison only measures the difference in the classifier.
    right_edge_score_fn: optional callback(snippet_index) -> float that re-scores
    trailing cluster snippets with a causal forward-only window so symmetric
    context smearing does not pull the segment end into real content.
    end_offset_seconds: subtract this many seconds from the detected end so
    skipping does not overshoot into real content.
    """
    sponsor_indices = []
    for index in range(len(snippets)):
        if probabilities[index][1] >= threshold:
            sponsor_indices.append(index)

    clusters = group_indices_into_clusters(snippets, sponsor_indices, max_gap_seconds, max_snippet_duration)

    segments = []
    for cluster in clusters:
        end_position = len(cluster) - 1
        if right_edge_score_fn is not None and right_trim_threshold > 0.0:
            steps = 0
            while end_position > 0 and steps < right_trim_max_steps:
                if right_edge_score_fn(cluster[end_position]) < right_trim_threshold:
                    end_position -= 1
                    steps += 1
                else:
                    break

        first_snippet = snippets[cluster[0]]
        last_snippet = snippets[cluster[end_position]]
        start = first_snippet["start"]
        raw_end = capped_snippet_end(last_snippet, max_snippet_duration)
        if end_offset_seconds > 0:
            end = max(start, raw_end - end_offset_seconds)
        else:
            end = raw_end
        # Shorter blocks are almost always single false alarms, not a sponsor read.
        if end - start < min_segment_seconds:
            continue
        segments.append({"start": start, "end": end})
    return segments
