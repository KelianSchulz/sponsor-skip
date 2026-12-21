"""Extra bounded [0, 1] snippet features shared between Python training/inference and JS.

Three feature groups:
  1. Relative video position (pos_rel, pos_early, pos_mid, pos_late_end)
  2. Proximity / bracketing relative to sponsor anchors (prox_after_intro,
     prox_before_cta, between_intro_and_cta)
  3. Whether the snippet lies inside a sponsor-titled YouTube chapter (in_sponsor_chapter)

All values stay in [0.0, 1.0] so they concatenate cleanly onto L2-normalized TF-IDF
vectors without an external scaler. Same arithmetic as computeExtraFeatures() in
extension/detector.js (parity-tested to 1e-9).
"""

import anchor_boundaries
import chapter_detector
import segment_merging

EXTRA_FEATURE_NAMES = [
    "pos_rel",
    "pos_early",
    "pos_mid",
    "pos_late_end",
    "prox_after_intro",
    "prox_before_cta",
    "between_intro_and_cta",
    "in_sponsor_chapter",
]

ANCHOR_PROXIMITY_WINDOW_SECONDS = 150.0
ANCHOR_TOLERANCE_SECONDS = 4.0
BRACKET_INTRO_LEAD_SECONDS = 2.0

# How prox_after_intro is computed (stored per model as "prox_after_intro_mode"):
#   "v8"    : 1 - gap/150 s for 150 s after every intro anchor (ml-v8). Stays high long
#             after a short read has ended -> segments run past the ad (EN overshoot).
#   "gated" : like v8, but ends as soon as the read is closed: the end of the first
#             call to action after the intro, or the start of a hand-back phrase
#             ("back to the video", "anyway", "so, let's ...").
#   "off"   : always 0 (model trained without the feature).
PROX_MODES = ("v8", "gated", "off")


def effective_video_duration(snippets, video_duration=None, chapters=None):
    """Consistent video duration in seconds (>= 1.0) even when metadata duration is missing."""
    duration = 1.0
    if video_duration is not None and float(video_duration) > duration:
        duration = float(video_duration)
    if chapters:
        for chapter in chapters:
            end_val = float(chapter.get("end", 0.0))
            if end_val > duration:
                duration = end_val
    if snippets:
        for snippet in snippets:
            end_val = segment_merging.capped_snippet_end(snippet)
            if end_val > duration:
                duration = end_val
    return duration


def snippet_midpoint(snippet):
    """Midpoint of a snippet using the capped snippet duration (<= 4 s)."""
    start = float(snippet["start"])
    end = segment_merging.capped_snippet_end(snippet)
    return start + (end - start) / 2.0


def build_intro_cta_brackets(intro_times, cta_times):
    """Return valid [intro_start - 2 s, cta_end] intervals where CTA follows intro within 150 s."""
    brackets = []
    for intro_start, _intro_end in intro_times:
        best_cta = None
        for cta_start, cta_end in cta_times:
            if cta_start >= intro_start and cta_start - intro_start <= ANCHOR_PROXIMITY_WINDOW_SECONDS:
                best_cta = (cta_start, cta_end)
                break
        if best_cta is not None:
            brackets.append((max(0.0, intro_start - BRACKET_INTRO_LEAD_SECONDS), best_cta[1]))
    return brackets


def sponsor_chapter_intervals(chapters):
    """Return [(start, end)] for chapters whose title unambiguously indicates sponsorship."""
    intervals = []
    if not chapters:
        return intervals
    for chapter in chapters:
        if not isinstance(chapter, dict):
            continue
        start = float(chapter.get("start", -1.0))
        end = float(chapter.get("end", -1.0))
        if start >= 0.0 and end > start and chapter_detector.is_sponsor_chapter_title(chapter.get("title", "")):
            intervals.append((start, end))
    return intervals


# Consecutive CTA anchors within this gap belong to one closing CTA cluster.
CTA_CLUSTER_MAX_GAP_SECONDS = 10.0
# A transition phrase must start at least this long after an intro to close it.
MIN_TRANSITION_AFTER_INTRO_SECONDS = 4.0


def intro_closing_times(intro_times, cta_times, transition_times):
    """For every intro, the second at which its read is closed (or None).

    Closed = end of the first contiguous CTA cluster starting at/after the intro,
    or start of the first hand-back phrase at least 4 s after the intro, whichever
    comes first.
    """
    closings = []
    for intro_start, _intro_end in intro_times:
        cta_closing = None
        for cta_start, cta_end in cta_times:
            if cta_start < intro_start:
                continue
            if cta_closing is None:
                cta_closing = cta_end
            elif cta_start - cta_closing <= CTA_CLUSTER_MAX_GAP_SECONDS:
                cta_closing = max(cta_closing, cta_end)
            else:
                break

        closing = cta_closing
        for transition_start in transition_times:
            if transition_start >= intro_start + MIN_TRANSITION_AFTER_INTRO_SECONDS:
                if closing is None or transition_start < closing:
                    closing = transition_start
                break
        closings.append(closing)
    return closings


def build_gated_intro_cta_brackets(intro_times, cta_times, closings):
    """Like build_intro_cta_brackets, but stops each bracket at its closing time."""
    brackets = []
    for intro_index in range(len(intro_times)):
        intro_start = intro_times[intro_index][0]
        closing = closings[intro_index]
        best_cta = None
        for cta_start, cta_end in cta_times:
            if cta_start >= intro_start and cta_start - intro_start <= ANCHOR_PROXIMITY_WINDOW_SECONDS:
                if closing is not None and cta_start > closing:
                    break
                best_cta = (cta_start, cta_end)
                break
        if best_cta is not None:
            bracket_end = best_cta[1]
            if closing is not None:
                bracket_end = min(bracket_end, closing)
            brackets.append((max(0.0, intro_start - BRACKET_INTRO_LEAD_SECONDS), bracket_end))
    return brackets


def compute_extra_features(
    snippets, anchor_hits, chapters=None, video_duration=None, causal=False, prox_mode="v8", transition_indices=None
):
    """Return one 8-float feature row per snippet, matching EXTRA_FEATURE_NAMES order.

    causal=True: used for causal right-edge trimming (re-scoring a trailing snippet
    without backward intro context so an earlier intro does not keep post-CTA content high).
    prox_mode: see PROX_MODES. transition_indices: snippet indices with a hand-back phrase
    (keyword_detector.find_transition_indices), only used by "gated".
    """
    if len(snippets) == 0:
        return []
    if prox_mode not in PROX_MODES:
        raise ValueError("unknown prox_mode " + str(prox_mode))

    duration = effective_video_duration(snippets, video_duration, chapters)
    intro_times = anchor_boundaries.anchor_times(snippets, anchor_hits, "intro")
    cta_times = anchor_boundaries.anchor_times(snippets, anchor_hits, "cta")
    brackets = build_intro_cta_brackets(intro_times, cta_times)
    chapter_intervals = sponsor_chapter_intervals(chapters)
    closings = [None] * len(intro_times)
    if prox_mode == "gated":
        transition_times = []
        for index in transition_indices or []:
            transition_times.append(float(snippets[index]["start"]))
        transition_times.sort()
        closings = intro_closing_times(intro_times, cta_times, transition_times)
        brackets = build_gated_intro_cta_brackets(intro_times, cta_times, closings)

    rows = []
    for snippet in snippets:
        midpoint = snippet_midpoint(snippet)
        rel_pos = midpoint / duration
        if rel_pos < 0.0:
            rel_pos = 0.0
        elif rel_pos > 1.0:
            rel_pos = 1.0

        pos_early = 1.0 if rel_pos < 0.25 else 0.0
        pos_mid = 1.0 if (0.25 <= rel_pos < 0.75) else 0.0
        pos_late_end = 1.0 if rel_pos >= 0.92 else 0.0

        prox_after_intro = 0.0
        if not causal and prox_mode != "off":
            for intro_index in range(len(intro_times)):
                intro_start = intro_times[intro_index][0]
                closing = closings[intro_index]
                # Gated: after the read is closed this intro no longer counts.
                if closing is not None and midpoint > closing:
                    continue
                if intro_start <= midpoint + ANCHOR_TOLERANCE_SECONDS:
                    gap = max(0.0, midpoint - intro_start)
                    if gap <= ANCHOR_PROXIMITY_WINDOW_SECONDS:
                        score = 1.0 - gap / ANCHOR_PROXIMITY_WINDOW_SECONDS
                        if score > prox_after_intro:
                            prox_after_intro = score

        prox_before_cta = 0.0
        for _cta_start, cta_end in cta_times:
            if cta_end >= midpoint - ANCHOR_TOLERANCE_SECONDS:
                gap = max(0.0, cta_end - midpoint)
                if gap <= ANCHOR_PROXIMITY_WINDOW_SECONDS:
                    score = 1.0 - gap / ANCHOR_PROXIMITY_WINDOW_SECONDS
                    if score > prox_before_cta:
                        prox_before_cta = score

        between_intro_and_cta = 0.0
        if not causal:
            for bracket_start, bracket_end in brackets:
                if bracket_start <= midpoint <= bracket_end:
                    between_intro_and_cta = 1.0
                    break

        in_sponsor_chapter = 0.0
        for ch_start, ch_end in chapter_intervals:
            if ch_start <= midpoint < ch_end:
                in_sponsor_chapter = 1.0
                break

        rows.append(
            [
                rel_pos,
                pos_early,
                pos_mid,
                pos_late_end,
                prox_after_intro,
                prox_before_cta,
                between_intro_and_cta,
                in_sponsor_chapter,
            ]
        )
    return rows
