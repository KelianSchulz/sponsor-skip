"""Correct classifier segment boundaries with sponsor anchors (used by ml-v7).

Why: the classifier scores every snippet on its own words. Next to a sponsor read
that alone goes wrong in two typical ways (seen on 1RsKsEpUH3c, a video ABOUT
influencer advertising):
  1. normal content that talks about ads scores high, so the segment starts long
     before the real announcement ("which brings me to today's sponsor") and
     the button counts down during normal content;
  2. the personal story inside the ad scores low, so the segment ends right
     after the announcement, exactly when the ad starts.
Anchors (keyword_detector.find_anchor_hits) say where a read opens (intro) and
closes (call to action). The rules below only move a boundary TO an anchor, and
only an end that already sits just after an intro is extended, so the
p90 overshoot limit of 5 s is not put at risk by long open-ended extensions.

Same rules as adjustSegmentsWithAnchors() in extension/detector.js.
"""

import keyword_detector
import segment_merging

# A classifier segment that starts more than this many seconds before the first
# intro anchor inside it is cut to start at that anchor.
MAX_LEAD_BEFORE_INTRO_SECONDS = 15
# Start this many seconds before the intro snippet (the announcement may begin mid-line).
INTRO_PADDING_BEFORE_SECONDS = 2
# A segment that ends at most this long after its last intro anchor "stops at the announcement".
MAX_TAIL_AFTER_INTRO_SECONDS = 20
# How far after the intro the closing call to action may be (a long ad read).
MAX_INTRO_TO_CTA_SECONDS = 150
# Like keyword_detector: stop slightly before the end of the CTA snippet.
CTA_END_OFFSET_SECONDS = 1
MIN_SEGMENT_SECONDS = 10


def anchor_times(snippets, anchor_hits, wanted_role):
    """Return [(start, end)] of the snippets with the wanted role, sorted by start."""
    times = []
    for index, role in anchor_hits:
        if role == wanted_role:
            snippet = snippets[index]
            times.append((snippet["start"], segment_merging.capped_snippet_end(snippet)))
    times.sort()
    return times


def first_cta_after(cta_times, after_seconds, intro_start):
    """The first CTA that starts after after_seconds and at most MAX_INTRO_TO_CTA_SECONDS after the intro."""
    for cta_start, cta_end in cta_times:
        if cta_start > after_seconds and cta_start - intro_start <= MAX_INTRO_TO_CTA_SECONDS:
            return cta_start, cta_end
    return None


def merge_segments(segments):
    """Sort and merge overlapping segments (copies, the input is not changed)."""
    ordered = sorted(segments, key=lambda segment: segment["start"])
    merged = []
    for segment in ordered:
        if len(merged) > 0 and segment["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], segment["end"])
        else:
            merged.append({"start": segment["start"], "end": segment["end"]})
    return merged


def adjust_segments_with_anchors(snippets, segments, anchor_hits):
    """Return new segments: classifier segments moved to anchors, plus intro->CTA pairs it missed."""
    intro_times = anchor_times(snippets, anchor_hits, "intro")
    cta_times = anchor_times(snippets, anchor_hits, "cta")
    adjusted = []

    for segment in segments:
        start = segment["start"]
        end = segment["end"]
        intros_inside = []
        for intro_start, _intro_end in intro_times:
            if start <= intro_start <= end:
                intros_inside.append(intro_start)

        if len(intros_inside) > 0:
            first_intro = intros_inside[0]
            # Rule 1: content before the announcement is not part of the ad.
            if first_intro - start > MAX_LEAD_BEFORE_INTRO_SECONDS:
                start = max(start, first_intro - INTRO_PADDING_BEFORE_SECONDS)
            # Rule 2: ends right after the announcement -> run to the closing call to action.
            last_intro = intros_inside[-1]
            if end - last_intro <= MAX_TAIL_AFTER_INTRO_SECONDS:
                cta = first_cta_after(cta_times, end, last_intro)
                if cta is not None:
                    end = max(end, cta[1] - CTA_END_OFFSET_SECONDS)
        adjusted.append({"start": start, "end": end})

    # Rule 3: an intro followed by its call to action that no classifier segment touches.
    for intro_start, _intro_end in intro_times:
        cta = first_cta_after(cta_times, intro_start, intro_start)
        if cta is None:
            continue
        pair = {"start": max(0.0, intro_start - INTRO_PADDING_BEFORE_SECONDS), "end": cta[1] - CTA_END_OFFSET_SECONDS}
        touches_existing = False
        for segment in adjusted:
            if segment["start"] < pair["end"] and pair["start"] < segment["end"]:
                touches_existing = True
                break
        if not touches_existing:
            adjusted.append(pair)

    result = []
    for segment in merge_segments(adjusted):
        if segment["end"] - segment["start"] >= MIN_SEGMENT_SECONDS:
            result.append(segment)
    return result


# A segment starting before this second counts as a sponsor at the very start of the video.
EARLY_SEGMENT_START_SECONDS = 30
# A hand-back phrase in the first seconds of a segment is part of the lead-in, not its end.
TRANSITION_MIN_OFFSET_SECONDS = 5
# Non-speech caption markers treated as silence when checking pauses after early ads.
NON_SPEECH_MARKERS = {"music", "musik", "applause", "laughter"}


def _is_non_speech_snippet(snippet):
    normalized = keyword_detector.normalize_text(snippet["text"])
    return normalized == "" or normalized in NON_SPEECH_MARKERS


def cap_segments_after_cta(
    snippets,
    segments,
    anchor_hits,
    max_after_cta_seconds,
    max_after_cta_early_seconds=None,
    transition_indices=None,
    transition_cut="off",
    early_pause_cut_seconds=None,
):
    """Structural guard against jumping too far (ml-v9).

    1. A segment that contains a call to action ends at most max_after_cta_seconds after
       the end of its LAST call to action (max_after_cta_early_seconds for segments that
       start in the first 30 s, where the read is often followed directly by the video).
    2. transition_cut "early" / "all": a hand-back phrase ("back to the video", a greeting)
       inside the segment, more than 5 s after its start and after its last call to
       action, ends the segment there ("early": only for segments in the first 30 s).
    3. early_pause_cut_seconds: for segments starting in the first 30 s, a speech pause
       (including [Music] bumpers) >= early_pause_cut_seconds at least 10 s after start
       and after any CTA inside the segment cuts the segment before the pause.
    Only ever moves ends earlier; segments shorter than MIN_SEGMENT_SECONDS are dropped.
    Same rules as capSegmentsAfterCta() in extension/detector.js.
    """
    cta_times = anchor_times(snippets, anchor_hits, "cta")
    transition_times = []
    for index in transition_indices or []:
        transition_times.append(float(snippets[index]["start"]))
    transition_times.sort()

    result = []
    for segment in segments:
        start = segment["start"]
        end = segment["end"]
        is_early = start < EARLY_SEGMENT_START_SECONDS
        last_cta_end = None
        for cta_start, cta_end in cta_times:
            if start - 2.0 <= cta_start <= end:
                last_cta_end = cta_end

        if last_cta_end is not None and max_after_cta_seconds is not None:
            allowed = max_after_cta_seconds
            if is_early and max_after_cta_early_seconds is not None:
                allowed = max_after_cta_early_seconds
            end = min(end, last_cta_end + allowed)

        if transition_cut == "all" or (transition_cut == "early" and is_early):
            earliest_cut = start + TRANSITION_MIN_OFFSET_SECONDS
            if last_cta_end is not None:
                earliest_cut = max(earliest_cut, last_cta_end)
            for transition_start in transition_times:
                if earliest_cut <= transition_start < end:
                    end = transition_start
                    break

        if is_early and early_pause_cut_seconds is not None:
            speech_snippets = []
            for snippet in snippets:
                if snippet["start"] < start - 1.0 or snippet["start"] >= end:
                    continue
                if _is_non_speech_snippet(snippet):
                    continue
                speech_snippets.append(snippet)
            for idx in range(len(speech_snippets) - 1):
                prev_end = segment_merging.capped_snippet_end(speech_snippets[idx])
                next_start = float(speech_snippets[idx + 1]["start"])
                if prev_end < start + MIN_SEGMENT_SECONDS:
                    continue
                if last_cta_end is not None and prev_end < last_cta_end:
                    continue
                if next_start - prev_end >= early_pause_cut_seconds:
                    end = min(end, prev_end)
                    break

        if end - start >= MIN_SEGMENT_SECONDS:
            result.append({"start": start, "end": end})
    return result
