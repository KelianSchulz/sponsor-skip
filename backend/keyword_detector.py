"""Rule-based sponsor detection using role-aware sponsor anchors (keyword-v6).

Separates intro anchors ("sponsored by"), call-to-action / outro anchors
("link in the description", "Rabattcode", ".com/"), and word-boundary weak hits
so segments never add trailing padding past a CTA end or bridge into real content.
"""

import re

import segment_merging

# Bump this whenever keywords or parameters change, so cached results from the
# old version are not returned anymore (the cache key includes the method name).
DETECTOR_VERSION = 6
METHOD_NAME = "keyword-v" + str(DETECTOR_VERSION)

# Explicit disclaimers ("not sponsored", "nicht gesponsert") must never trigger a hit.
NEGATION_PHRASES = [
    "not sponsored",
    "not sponsoring",
    "isn't sponsored",
    "no sponsor",
    "nicht gesponsert",
    "kein sponsor",
    "keine bezahlte werbung",
]

# Phrases that typically open a sponsor read.
INTRO_KEYWORDS = [
    # English
    "sponsored by",
    "sponsor of this video",
    "today's sponsor",
    "thanks to our sponsor",
    "brought to you by",
    "thank you to",
    # German
    "sponsert",
    "unser sponsor",
    "unser heutiger sponsor",
    "sponsor dieses videos",
    "unterstützt von",
    "präsentiert von",
    "werbepartner",
    "in kooperation mit",
]

# Call-to-action and closing phrases that typically sit in the last few seconds of an ad.
CTA_KEYWORDS = [
    # English
    "promo code",
    "use code",
    "use my link",
    "link in the description",
    "% off",
    "percent off",
    "free trial",
    ".com/",
    "for sponsoring",
    # German
    "sponsern",
    "rabattcode",
    "gutscheincode",
    "mit dem code",
    "mit meinem code",
    "prozent rabatt",
    "link in der beschreibung",
    "link ist in der beschreibung",
    "link findet ihr in der beschreibung",
    "link in der videobeschreibung",
    "link unten in der beschreibung",
    "werbung ende",
    "end of advertisement",
]

# Explicit end-of-ad markers: never merge subsequent hits into the same cluster.
EXPLICIT_STOP_PHRASES = [
    "werbung ende",
    "end of advertisement",
]

# Ambiguous single terms matched on word boundaries only so "werbung" does not
# match "Bewerbungsgespräch" and "discount" does not match "Discounter".
WEAK_KEYWORD_PATTERNS = [
    re.compile(r"\bsponsor(?:ed|ing|s)?\b"),
    re.compile(r"\bdiscount\b"),
    re.compile(r"\bsign up\b"),
    re.compile(r"\bwerbung\b"),
]

# Combined list kept for readability and external inspection.
SPONSOR_KEYWORDS = INTRO_KEYWORDS + CTA_KEYWORDS + ["sponsor", "discount", "sign up", "werbung"]

# Calibrated on EN validation split (12 videos) and de_calib (25 videos) to keep
# p90 overshoot well below 5 s (EN_val p90=0.17 s, de_calib p90=0.00 s).
MAX_SNIPPET_DURATION_SECONDS = segment_merging.MAX_SNIPPET_DURATION_SECONDS
SHORT_GAP_SECONDS = 20
LONG_GAP_TO_CTA_SECONDS = 85
MAX_CTA_TO_WEAK_GAP_SECONDS = 5
PADDING_BEFORE_SECONDS = 5
CTA_ONLY_PADDING_BEFORE_SECONDS = 25
INTRO_ONLY_PADDING_AFTER_SECONDS = 12
WEAK_ONLY_PADDING_AFTER_SECONDS = 4
CTA_END_OFFSET_SECONDS = 1
MIN_SEGMENT_SECONDS = 8
SPAN_NO_POST_PADDING_SECONDS = 12


def classify_keyword_snippet(text):
    """Return "cta", "intro", "weak", or None for a single snippet text."""
    lowercase_text = text.lower()
    for phrase in NEGATION_PHRASES:
        if phrase in lowercase_text:
            return None
    for keyword in CTA_KEYWORDS:
        if keyword in lowercase_text:
            return "cta"
    for keyword in INTRO_KEYWORDS:
        if keyword in lowercase_text:
            return "intro"
    for pattern in WEAK_KEYWORD_PATTERNS:
        if pattern.search(lowercase_text) is not None:
            return "weak"
    return None


def snippet_contains_keyword(text):
    return classify_keyword_snippet(text) is not None


def find_keyword_hits(snippets):
    """Return only the snippets that contain at least one sponsor keyword."""
    hits = []
    for snippet in snippets:
        if snippet_contains_keyword(snippet["text"]):
            hits.append(snippet)
    return hits


def has_explicit_stop(text):
    lowercase_text = text.lower()
    for phrase in EXPLICIT_STOP_PHRASES:
        if phrase in lowercase_text:
            return True
    return False


def cluster_has_opening_role(cluster):
    for _, role in cluster:
        if role == "intro" or role == "weak":
            return True
    return False


def detect_segments(snippets):
    """Return a list of {"start": seconds, "end": seconds} sponsor segments."""
    labeled_hits = []
    for snippet in snippets:
        role = classify_keyword_snippet(snippet["text"])
        if role is not None:
            labeled_hits.append((snippet, role))

    if len(labeled_hits) == 0:
        return []

    clusters = []
    current_cluster = []
    cluster_closed_pair = False

    for snippet, role in labeled_hits:
        if len(current_cluster) == 0:
            current_cluster = [(snippet, role)]
            cluster_closed_pair = False
            continue

        previous_snippet, previous_role = current_cluster[-1]
        previous_end = segment_merging.capped_snippet_end(previous_snippet, MAX_SNIPPET_DURATION_SECONDS)
        gap = snippet["start"] - previous_end

        can_merge = False
        if not has_explicit_stop(previous_snippet["text"]):
            if gap <= SHORT_GAP_SECONDS:
                # Avoid pulling a stray weak word after a completed CTA.
                if previous_role == "cta" and role == "weak" and gap > MAX_CTA_TO_WEAK_GAP_SECONDS:
                    can_merge = False
                else:
                    can_merge = True
            elif gap <= LONG_GAP_TO_CTA_SECONDS and role == "cta" and not cluster_closed_pair:
                # Bridge the product story between an intro and its closing CTA, never beyond.
                can_merge = True

        if can_merge:
            if cluster_has_opening_role(current_cluster) and role == "cta":
                cluster_closed_pair = True
            current_cluster.append((snippet, role))
        else:
            clusters.append(current_cluster)
            current_cluster = [(snippet, role)]
            cluster_closed_pair = False

    if len(current_cluster) > 0:
        clusters.append(current_cluster)

    segments = []
    for cluster in clusters:
        first_snippet, first_role = cluster[0]
        last_snippet, last_role = cluster[-1]
        raw_start = first_snippet["start"]
        raw_end = segment_merging.capped_snippet_end(last_snippet, MAX_SNIPPET_DURATION_SECONDS)
        span = raw_end - raw_start

        # A standalone CTA hit sits at the end of the ad: extend backward into the ad
        # rather than forward into real content.
        if first_role == "cta" and len(cluster) == 1:
            start = max(0.0, raw_start - CTA_ONLY_PADDING_BEFORE_SECONDS)
        else:
            start = max(0.0, raw_start - PADDING_BEFORE_SECONDS)

        if last_role == "cta" or span >= SPAN_NO_POST_PADDING_SECONDS:
            end = max(start, raw_end - CTA_END_OFFSET_SECONDS)
        elif last_role == "intro":
            end = raw_end + INTRO_ONLY_PADDING_AFTER_SECONDS
        else:
            end = raw_end + WEAK_ONLY_PADDING_AFTER_SECONDS

        if end - start < MIN_SEGMENT_SECONDS:
            continue
        segments.append({"start": start, "end": end})
    return segments
