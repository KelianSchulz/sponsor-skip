"""Direct sponsor segment detection from unambiguous YouTube chapter titles.

When a creator explicitly labels a chapter "Sponsor", "Werbung", "Ad Read", etc.,
its timestamps give clean segment boundaries directly. Ambiguous discussion titles
(e.g. "Why YouTube Ads Suck", quoted '"ad"', or combined "Ads & Intro") and
unreasonably long unclosed chapters (> 180 s) are ignored so we never skip normal
content.

Same patterns and rules as extension/detector.js (parity-tested).
"""

import re

import caption_text
import segment_merging

MAX_CHAPTER_TITLE_LENGTH = 60
MIN_CHAPTER_SECONDS = 10.0
MAX_CHAPTER_SECONDS = 180.0
DEFAULT_CHAPTER_END_OFFSET_SECONDS = 1.0
DEFAULT_SILENCE_GAP_CAP_SECONDS = 6.0
DEFAULT_TOUCH_MARGIN_SECONDS = 5.0

# Reject quoted references ("ad", 'sponsor') which usually denote meta-discussion.
CHAPTER_QUOTED_PATTERN = r"[\"“”„'](ad|ads|sponsor|werbung)[\"“”„']"
# Reject combined chapters such as "Ads & Intro" or "Intro + Sponsor" whose end overshoots the ad.
CHAPTER_COMBINED_REJECT_PATTERN = r"\b(intro|introduction|outro|conclusion|fazit|begrüßung)\b"

# Unambiguous sponsor/ad chapter title patterns (matched on normalized lowercase text).
# Note: bare plural "ads" is intentionally excluded because creators use "Ads" for topic chapters.
SPONSOR_CHAPTER_PATTERNS = [
    r"^(sponsor|sponsored|sponsorship|sponsors|werbung|anzeige|werbepartner|ad|ad read|ad break|paid promotion)$",
    r"\b(sponsored by|sponsor break|sponsor segment|sponsor spot|ad read|ad break|ad spot|word from our sponsor|today'?s sponsor|video sponsor|thanks to our sponsor|thank you to our sponsor|unser sponsor|heutiger sponsor|sponsor des videos|präsentiert von|unterstützt von|bezahlte werbung|werbepartner|paid promotion)\b",
    r"[\(\[\|\-–—:]\s*(sponsor|sponsored|sponsorship|werbung|anzeige|ad|ad read|ad break)\s*[\)\]]?$",
    r"^(sponsor|sponsored|sponsorship|werbung|anzeige|ad|ad read|ad break)\s*[\|\-–—:]",
    r"^[\w .&+'-]{1,28}\s+(sponsor|sponsorship|ad read|ad break|werbung|anzeige)$",
]

CHAPTER_QUOTED_REGEX = re.compile(CHAPTER_QUOTED_PATTERN)
CHAPTER_COMBINED_REJECT_REGEX = re.compile(CHAPTER_COMBINED_REJECT_PATTERN)
SPONSOR_CHAPTER_REGEXES = [re.compile(pattern) for pattern in SPONSOR_CHAPTER_PATTERNS]


def normalize_chapter_title(title):
    """Normalize chapter title text consistently across Python and JS."""
    cleaned = caption_text.normalize_caption_text(str(title or "")).lower()
    cleaned = cleaned.replace("’", "'").replace("‘", "'")
    return cleaned.strip()


def is_sponsor_chapter_title(title):
    """Return True when title unambiguously labels a sponsor/ad chapter."""
    cleaned = normalize_chapter_title(title)
    if not cleaned or len(cleaned) > MAX_CHAPTER_TITLE_LENGTH:
        return False
    if CHAPTER_QUOTED_REGEX.search(cleaned) is not None:
        return False
    if CHAPTER_COMBINED_REJECT_REGEX.search(cleaned) is not None:
        return False
    for regex in SPONSOR_CHAPTER_REGEXES:
        if regex.search(cleaned) is not None:
            return True
    return False


def sponsor_segments_from_chapters(
    chapters,
    snippets=None,
    end_offset_seconds=DEFAULT_CHAPTER_END_OFFSET_SECONDS,
    min_seconds=MIN_CHAPTER_SECONDS,
    max_seconds=MAX_CHAPTER_SECONDS,
    silence_gap_cap_seconds=DEFAULT_SILENCE_GAP_CAP_SECONDS,
):
    """Return [{"start", "end"}] for every unambiguous sponsor chapter within sane duration bounds."""
    if not chapters:
        return []
    segments = []
    for chapter in chapters:
        if not isinstance(chapter, dict):
            continue
        title = chapter.get("title", "")
        if not is_sponsor_chapter_title(title):
            continue
        start = float(chapter.get("start", -1.0))
        end = float(chapter.get("end", -1.0))
        duration = end - start
        if start < 0.0 or duration < min_seconds or duration > max_seconds:
            continue

        adjusted_end = end
        # If captions inside the chapter end well before the next chapter marker (silence/music gap),
        # trim to the last caption end inside the chapter so we do not jump past a dead tail.
        if snippets and silence_gap_cap_seconds > 0.0:
            last_inside_end = None
            for snippet in snippets:
                snip_start = float(snippet["start"])
                if start - 2.0 <= snip_start < end:
                    snip_end = segment_merging.capped_snippet_end(snippet)
                    if last_inside_end is None or snip_end > last_inside_end:
                        last_inside_end = snip_end
            if last_inside_end is not None and end - last_inside_end > silence_gap_cap_seconds:
                adjusted_end = min(adjusted_end, last_inside_end)

        if end_offset_seconds > 0.0:
            adjusted_end = max(start, adjusted_end - end_offset_seconds)
        if adjusted_end - start < min_seconds:
            continue
        segments.append({"start": start, "end": adjusted_end})

    segments.sort(key=lambda seg: seg["start"])
    return segments


def merge_chapter_and_detected_segments(
    chapter_segments,
    detected_segments,
    touch_margin_seconds=DEFAULT_TOUCH_MARGIN_SECONDS,
):
    """Take direct chapter boundaries for any matching region; keep non-overlapping detections."""
    if not chapter_segments:
        return list(detected_segments)

    combined = []
    for chapter_seg in chapter_segments:
        combined.append({"start": chapter_seg["start"], "end": chapter_seg["end"]})

    for detected in detected_segments:
        touches_chapter = False
        for chapter_seg in chapter_segments:
            if (
                detected["start"] <= chapter_seg["end"] + touch_margin_seconds
                and chapter_seg["start"] <= detected["end"] + touch_margin_seconds
            ):
                touches_chapter = True
                break
        if not touches_chapter:
            combined.append({"start": detected["start"], "end": detected["end"]})

    combined.sort(key=lambda seg: seg["start"])
    merged = []
    for seg in combined:
        if len(merged) > 0 and seg["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], seg["end"])
        else:
            merged.append({"start": seg["start"], "end": seg["end"]})
    return merged
