"""Turn individual sponsor snippets into sponsor segments. Shared by all detectors."""


def group_snippets_into_clusters(snippets, max_gap_seconds):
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
        previous_snippet_end = previous_snippet["start"] + previous_snippet["duration"]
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


def cluster_to_segment(cluster):
    """Return {"start", "end"} from the first snippet's start to the last snippet's end."""
    first_snippet = cluster[0]
    last_snippet = cluster[-1]
    return {
        "start": first_snippet["start"],
        "end": last_snippet["start"] + last_snippet["duration"],
    }


def segments_from_probabilities(
    snippets, probabilities, threshold, max_gap_seconds, min_segment_seconds, end_offset_seconds=0
):
    """Turn per-snippet classifier output into {"start", "end"} segments.

    probabilities is what predict_proba returns: one row per snippet,
    [probability "no sponsor", probability "sponsor"]. Shared by the ml and the
    embed detector, so both build segments in exactly the same way and a
    comparison only measures the difference in the classifier.
    end_offset_seconds: subtract this many seconds from the detected end so
    skipping does not overshoot into real content.
    """
    sponsor_snippets = []
    for index in range(len(snippets)):
        if probabilities[index][1] >= threshold:
            sponsor_snippets.append(snippets[index])

    clusters = group_snippets_into_clusters(sponsor_snippets, max_gap_seconds)

    segments = []
    for cluster in clusters:
        segment = cluster_to_segment(cluster)
        if end_offset_seconds > 0:
            segment = {
                "start": segment["start"],
                "end": max(segment["start"], segment["end"] - end_offset_seconds),
            }
        # Shorter blocks are almost always single false alarms, not a sponsor read.
        if segment["end"] - segment["start"] < min_segment_seconds:
            continue
        segments.append(segment)
    return segments
