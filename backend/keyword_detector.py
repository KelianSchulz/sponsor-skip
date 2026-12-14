"""Baseline sponsor detection: look for typical sponsor phrases in the transcript.

Deliberately simple. v3 will measure how good (or bad) this is.
"""

# Bump this whenever keywords or parameters change, so cached results from the
# old version are not returned anymore (the cache key includes the method name).
DETECTOR_VERSION = 1
METHOD_NAME = "keyword-v" + str(DETECTOR_VERSION)

# All lowercase, because we compare against the lowercased snippet text.
SPONSOR_KEYWORDS = [
    # English
    "sponsored by",
    "sponsor of this video",
    "today's sponsor",
    "thanks to our sponsor",
    "promo code",
    "use code",
    "link in the description",
    "% off",
    "free trial",
    # German
    "gesponsert",
    "unser sponsor",
    "rabattcode",
    "werbung",
    "link in der beschreibung",
]

# A sponsor read is one continuous block, but keywords inside it can be some
# distance apart. Hits closer than this belong to the same block.
MAX_GAP_SECONDS = 45

# A single hit is too often a false alarm (e.g. "link in the description" at
# the end of a video). Requiring two hits trades some recall for precision.
MIN_HITS = 2


def snippet_contains_keyword(text):
    lowercase_text = text.lower()
    for keyword in SPONSOR_KEYWORDS:
        if keyword in lowercase_text:
            return True
    return False


def find_keyword_hits(snippets):
    """Return only the snippets that contain at least one sponsor keyword."""
    hits = []
    for snippet in snippets:
        if snippet_contains_keyword(snippet["text"]):
            hits.append(snippet)
    return hits


def group_hits_into_clusters(hits):
    """Group hits that are close in time. Expects hits sorted by start time."""
    clusters = []
    current_cluster = []

    for hit in hits:
        if len(current_cluster) == 0:
            current_cluster.append(hit)
            continue

        previous_hit = current_cluster[-1]
        previous_hit_end = previous_hit["start"] + previous_hit["duration"]
        gap = hit["start"] - previous_hit_end

        if gap <= MAX_GAP_SECONDS:
            current_cluster.append(hit)
        else:
            clusters.append(current_cluster)
            current_cluster = [hit]

    if len(current_cluster) > 0:
        clusters.append(current_cluster)

    return clusters


def detect_segments(snippets):
    """Return a list of {"start": seconds, "end": seconds} sponsor segments."""
    hits = find_keyword_hits(snippets)
    clusters = group_hits_into_clusters(hits)

    segments = []
    for cluster in clusters:
        if len(cluster) < MIN_HITS:
            continue

        first_hit = cluster[0]
        last_hit = cluster[-1]
        segments.append(
            {
                "start": first_hit["start"],
                "end": last_hit["start"] + last_hit["duration"],
            }
        )
    return segments
