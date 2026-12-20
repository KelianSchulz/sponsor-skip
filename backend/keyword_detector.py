"""Baseline sponsor detection: look for typical sponsor phrases in the transcript.

Deliberately simple. v3 will measure how good (or bad) this is.
"""

import segment_merging

# Bump this whenever keywords or parameters change, so cached results from the
# old version are not returned anymore (the cache key includes the method name).
DETECTOR_VERSION = 5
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
    # Added in keyword-v4. Chosen by counting hits inside vs. outside sponsor
    # snippets on the 62 TRAINING videos only (never on test videos):
    # "sponsor" 37 inside / 20 outside (covers "sponsored", "our sponsor" ...),
    # "sign up" 10/3, ".com/" 6/1, "thank you to" 3/0, "use my link" 2/0.
    "sponsor",
    "sign up",
    ".com/",
    "thank you to",
    "use my link",
    "percent off",
    "discount",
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

# The values below were chosen in keyword-v4 by trying combinations on the 62
# TRAINING videos (segment-level F1) and checked once on the test sets.
#   keyword-v3 (45 s, 2 hits, no padding): train F1 0.15, 51 of 62 videos without detection
#   keyword-v4 (90 s, 1 hit, 5 s / 30 s padding): train F1 0.50, 18 of 62 without detection

# A sponsor read is one continuous block, but keywords inside it can be far
# apart (the name at the start, the code at the end). Hits closer than this
# belong to the same block.
MAX_GAP_SECONDS = 90

# keyword-v3 required two hits, which left most videos without any detection.
# With the longer list one hit is enough; the false alarms this adds cost less
# than the ads that were missed before.
MIN_HITS = 1

# Keywords usually sit at the start of a read ("this video is sponsored by"),
# and the read goes on after the last keyword. Calibrated on EN validation + de_calib
# to 15 s (down from 30 s in v4) so skipping rarely overshoots into real content.
PADDING_BEFORE_SECONDS = 5
PADDING_AFTER_SECONDS = 15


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
        segment = segment_merging.cluster_to_segment(cluster)
        # max(0, ...): a segment must not start before the video starts.
        start = max(0, segment["start"] - PADDING_BEFORE_SECONDS)
        end = segment["end"] + PADDING_AFTER_SECONDS
        segments.append({"start": start, "end": end})
    return segments
