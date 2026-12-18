"""Baseline sponsor detection: look for typical sponsor phrases in the transcript.

Deliberately simple. v3 will measure how good (or bad) this is.
"""

import segment_merging

# Bump this whenever keywords or parameters change, so cached results from the
# old version are not returned anymore (the cache key includes the method name).
DETECTOR_VERSION = 3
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
    # "sponsert" also matches "gesponsert"; "sponsern" catches "danke fürs Sponsern".
    "sponsert",
    "sponsern",
    "unser sponsor",
    "sponsor dieses videos",
    "unterstützt von",
    "präsentiert von",
    "werbepartner",
    "in kooperation mit",
    "rabattcode",
    "gutscheincode",
    "mit dem code",
    "mit meinem code",
    # Auto-generated captions write "%" as a word.
    "prozent rabatt",
    "werbung",
    "link in der beschreibung",
    # Spoken variants: words between "Link" and "Beschreibung" break the phrase above.
    "link ist in der beschreibung",
    "link findet ihr in der beschreibung",
    "link in der videobeschreibung",
    "link unten in der beschreibung",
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


def detect_segments(snippets):
    """Return a list of {"start": seconds, "end": seconds} sponsor segments."""
    hits = find_keyword_hits(snippets)
    clusters = segment_merging.group_snippets_into_clusters(hits, MAX_GAP_SECONDS)

    segments = []
    for cluster in clusters:
        if len(cluster) < MIN_HITS:
            continue
        segments.append(segment_merging.cluster_to_segment(cluster))
    return segments
