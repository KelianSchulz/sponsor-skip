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


def compute_extra_features(snippets, anchor_hits, chapters=None, video_duration=None, causal=False):
    """Return one 8-float feature row per snippet, matching EXTRA_FEATURE_NAMES order.

    causal=True: used for causal right-edge trimming (re-scoring a trailing snippet
    without backward intro context so an earlier intro does not keep post-CTA content high).
    """
    if len(snippets) == 0:
        return []

    duration = effective_video_duration(snippets, video_duration, chapters)
    intro_times = anchor_boundaries.anchor_times(snippets, anchor_hits, "intro")
    cta_times = anchor_boundaries.anchor_times(snippets, anchor_hits, "cta")
    brackets = build_intro_cta_brackets(intro_times, cta_times)
    chapter_intervals = sponsor_chapter_intervals(chapters)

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
        if not causal:
            for intro_start, _intro_end in intro_times:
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
