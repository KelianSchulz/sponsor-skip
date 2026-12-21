"""Rule-based sponsor detection using role-aware sponsor anchors (keyword-v7).

Separates intro anchors ("sponsored by"), call-to-action / outro anchors
("link in the description", "Rabattcode", ".com/"), and word-boundary weak hits
so segments never add trailing padding past a CTA end or bridge into real content.

v7: anchors are regular expressions on NORMALIZED text (see normalize_text), and
each snippet is searched together with the next one, because auto-generated
captions break phrases across lines ("klickt dafür auf" / "auf den Link in meiner
Beschreibung"). Browser captions (punctuated, other line breaks) and the training
data then look the same to the rules.
"""

import re

import caption_text
import chapter_detector
import segment_merging

# Bump this whenever keywords or parameters change, so cached results from the
# old version are not returned anymore (the cache key includes the method name).
DETECTOR_VERSION = 8
METHOD_NAME = "keyword-v" + str(DETECTOR_VERSION)
USES_VIDEO_CONTEXT = True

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

# Phrases that typically open a sponsor read. Matched on normalized text (lower case,
# punctuation removed), so "Today's video sponsor, Journey Print." is found as well.
INTRO_PATTERNS = [
    # English
    r"\bsponsored by\b",
    r"\bsponsor of (this|today's|the) video\b",
    r"\btoday's (video )?sponsor\b",
    r"\bthanks to (our|today's|this video's) sponsor\b",
    r"\bbrought to you by\b",
    r"\bthank you to\b",
    # German ("gesponsert" is in "nicht gesponsert" too, handled by NEGATION_PHRASES)
    r"sponsert",
    r"\bunser sponsor\b",
    r"\bheutigen? sponsor\b",
    r"\bheutiger sponsor\b",
    r"\bsponsor (dieses|des|von diesem) videos?\b",
    r"\bunterstützt von\b",
    r"\bpräsentiert von\b",
    r"\bwerbepartner\b",
    r"\bin kooperation mit\b",
]

# Call-to-action and closing phrases that typically sit in the last few seconds of an ad.
CTA_PATTERNS = [
    # English
    r"\bpromo code\b",
    r"\buse (my |the |our )?code\b",
    r"\buse my link\b",
    r"\blink (is )?(in|down in|below in) (the|my|our) description\b",
    r"\d ?% off\b",
    r"\bpercent off\b",
    r"\bfree trial\b",
    r"\.com/",
    r"\bfor sponsoring\b",
    # German
    r"\bsponsern\b",
    r"\b(rabatt|gutschein)code\b",
    r"\b(mit|nutzt|benutzt|verwendet) (dafür )?(dem|meinem|meinen|unserem|unseren|den) code\b",
    r"\d ?(%|prozent) rabatt\b",
    r"\blink (ist |findet ihr |findest du )?(unten |direkt )?in (der|meiner|unserer) (video)?beschreibung\b",
    r"\bwerbung ende\b",
    r"\bend of advertisement\b",
]

# Phrases that hand back from an ad read to the real video ("back to the video",
# "anyway", "so, let's ...", a greeting right after a pre-roll ad). Not used by the
# keyword detector itself: ml-v9 uses them to stop the "just after an intro" feature
# and to cut segments that run past the hand-over. Chosen on training data, where
# they occur 20-180x more often in the 15 s after an ad than inside it
# (bare "so" was only 1.3x and is therefore not in the list).
TRANSITION_PATTERNS = [
    r"\b(back to|on with|onto) (the |this |today's |our |my )?(video|show|episode|story|topic|list|countdown|build|review|main event|content)\b",
    r"\b(let's|lets|let us) (get |jump |dive |head |go )?(right )?(back|into it|into the video|started|begin)\b",
    r"\bwith (all )?that (out of the way|being said|said)\b",
    r"^(and )?anyways?\b",
    r"\banyways? (back|let's|lets|now|moving|on|today|here|we)\b",
    r"^(so|alright|all right|okay|ok|now) (let's|lets|back to|moving on|on with|today we|in today's|in this video|without further ado|with that|anyways?|first|here's|here is)\b",
    r"^(hi|hey|hello) (everyone|everybody|guys|folks|there|friends)\b",
    r"\bwelcome (back )?to (the|my|another|this|today's)\b",
    r"\bwithout further ado\b",
]
TRANSITION_REGEXES = [re.compile(pattern) for pattern in TRANSITION_PATTERNS]

# Explicit end-of-ad markers: never merge subsequent hits into the same cluster.
EXPLICIT_STOP_PHRASES = [
    "werbung ende",
    "end of advertisement",
]

# Ambiguous single terms matched on word boundaries only so "werbung" does not
# match "Bewerbungsgespräch" and "discount" does not match "Discounter".
WEAK_PATTERNS = [
    r"\bsponsor(ed|ing|s)?\b",
    r"\bdiscount\b",
    r"\bsign up\b",
    r"\bwerbung\b",
]

INTRO_REGEXES = [re.compile(pattern) for pattern in INTRO_PATTERNS]
CTA_REGEXES = [re.compile(pattern) for pattern in CTA_PATTERNS]
WEAK_REGEXES = [re.compile(pattern) for pattern in WEAK_PATTERNS]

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


# Characters that only separate words. "." is removed only before a space or at the end,
# so "incogni.com/ct3003" and "z.B." keep their inner dots.
SEPARATOR_PATTERN = re.compile(r"[,!?;:\"“”„«»()\[\]…–—_*-]")
SENTENCE_DOT_PATTERN = re.compile(r"\.(?=\s|$)")
PERCENT_PATTERN = re.compile(r"\s*%\s*")
SPACES_PATTERN = re.compile(r"\s+")


def normalize_text(text):
    """Lower case, curly apostrophes straightened, punctuation removed, "20%off" -> "20 % off".

    Same steps as normalizeText() in extension/detector.js.
    """
    normalized = caption_text.normalize_caption_text(text).lower()
    normalized = normalized.replace("’", "'").replace("‘", "'")
    normalized = SEPARATOR_PATTERN.sub(" ", normalized)
    normalized = SENTENCE_DOT_PATTERN.sub(" ", normalized)
    normalized = PERCENT_PATTERN.sub(" % ", normalized)
    normalized = SPACES_PATTERN.sub(" ", normalized)
    return normalized.strip()


def starts_in_first_part(regexes, joined_text, first_part_length):
    """True if one of the regexes matches and the match starts inside the first part.

    The first part is the current snippet, the rest is the next snippet. A phrase
    that starts in the next snippet belongs to that snippet, not to this one.
    """
    for regex in regexes:
        for match in regex.finditer(joined_text):
            if match.start() < first_part_length:
                return True
    return False


def classify_keyword_snippet(text, next_text="", previous_text=""):
    """Return "cta", "intro", "weak", or None for one snippet.

    next_text: the following snippet, so a phrase broken across two caption lines
    still counts (for the snippet it starts in). previous_text: only used for the
    negation check ("this video is not" / "sponsored by anyone").
    """
    own = normalize_text(text)
    following = normalize_text(next_text)
    previous = normalize_text(previous_text)
    negation_window = (previous + " " + own + " " + following).strip()
    for phrase in NEGATION_PHRASES:
        if phrase in negation_window:
            return None
    joined = own
    if following:
        joined = own + " " + following
    if starts_in_first_part(CTA_REGEXES, joined, len(own)):
        return "cta"
    if starts_in_first_part(INTRO_REGEXES, joined, len(own)):
        return "intro"
    for regex in WEAK_REGEXES:
        if regex.search(own) is not None:
            return "weak"
    return None


def snippet_contains_keyword(text):
    return classify_keyword_snippet(text) is not None


def find_anchor_hits(snippets):
    """Return [(snippet index, role)] for every snippet with a sponsor anchor (see classify_keyword_snippet)."""
    hits = []
    for index in range(len(snippets)):
        previous_text = ""
        next_text = ""
        if index > 0:
            previous_text = snippets[index - 1]["text"]
        if index + 1 < len(snippets):
            next_text = snippets[index + 1]["text"]
        role = classify_keyword_snippet(snippets[index]["text"], next_text, previous_text)
        if role is not None:
            hits.append((index, role))
    return hits


def find_transition_indices(snippets):
    """Return snippet indices where a hand-back phrase (TRANSITION_PATTERNS) starts.

    Matches across snippet i and i+1 (like CTA/intro anchors) so phrases broken
    across two caption lines ("let's get" / "back to the video") are still caught.
    """
    indices = []
    for index in range(len(snippets)):
        own = normalize_text(snippets[index]["text"])
        if not own:
            continue
        following = ""
        if index + 1 < len(snippets):
            following = normalize_text(snippets[index + 1]["text"])
        joined = own + " " + following if following else own
        if starts_in_first_part(TRANSITION_REGEXES, joined, len(own)):
            indices.append(index)
    return indices


def find_keyword_hits(snippets):
    """Return only the snippets that contain at least one sponsor keyword."""
    hits = []
    for index, _role in find_anchor_hits(snippets):
        hits.append(snippets[index])
    return hits


def has_explicit_stop(text):
    normalized = normalize_text(text)
    for phrase in EXPLICIT_STOP_PHRASES:
        if phrase in normalized:
            return True
    return False


def cluster_has_opening_role(cluster):
    for _, role in cluster:
        if role == "intro" or role == "weak":
            return True
    return False


def detect_segments(snippets, chapters=None, video_duration=None):
    """Return a list of {"start": seconds, "end": seconds} sponsor segments."""
    chapter_segments = chapter_detector.sponsor_segments_from_chapters(chapters, snippets=snippets)
    labeled_hits = []
    for index, role in find_anchor_hits(snippets):
        labeled_hits.append((snippets[index], role))

    if len(labeled_hits) == 0:
        return chapter_segments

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
    return chapter_detector.merge_chapter_and_detected_segments(chapter_segments, segments)
