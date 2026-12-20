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
