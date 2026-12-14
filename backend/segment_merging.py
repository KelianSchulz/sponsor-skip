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
