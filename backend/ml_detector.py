"""Sponsor detection with trained classifiers (TF-IDF + Logistic Regression).

Supports both the English model (ml-v8) and the German browser-data model (ml-de-v8).
v8 uses a two-stage refitted compact vocabulary with exact 5/6-decimal rounded
weights so Python and JavaScript (extension/detector.js) compute identical TF-IDF
L2 norms, logits, probabilities, and segments.

Also stays compatible with legacy bare scikit-learn Pipelines and FakeModel in
unit tests.
"""

import math
from pathlib import Path

import joblib
import numpy

import anchor_boundaries
import caption_text
import chapter_detector
import extra_features
import hmm_decoder
import keyword_detector
import segment_merging

# Bump for every newly trained model (more data, new features, new parameters).
# Keep DE_DETECTOR_VERSION separate so ml-de-v8 stays untouched when EN moves to v9.
DETECTOR_VERSION = 9
DE_DETECTOR_VERSION = 8
METHOD_NAME = "ml-v" + str(DETECTOR_VERSION)
DE_METHOD_NAME = "ml-de-v" + str(DE_DETECTOR_VERSION)

MODEL_PATH = Path(__file__).parent / "models" / (METHOD_NAME + ".joblib")
DE_MODEL_PATH = Path(__file__).parent / "models" / (DE_METHOD_NAME + ".joblib")

USES_VIDEO_CONTEXT = True

CONTEXT_SNIPPETS = 2
SPONSOR_THRESHOLD = 0.5
MAX_GAP_SECONDS = 10
MIN_SEGMENT_SECONDS = 10

RIGHT_LOOKAHEAD_SNIPPETS = 1
RIGHT_TRIM_THRESHOLD = 0.30
RIGHT_TRIM_MAX_STEPS = 2
END_OFFSET_SECONDS = 2
USE_ANCHOR_BOUNDARIES = True

_loaded_model = None
_loaded_de_model = None


class ModelNotAvailableError(Exception):
    """The model file does not exist yet (run train_v8_models.py first)."""


def model_is_available():
    return _loaded_model is not None or MODEL_PATH.exists()


def de_model_is_available():
    return _loaded_de_model is not None or DE_MODEL_PATH.exists()


def load_model():
    global _loaded_model
    if _loaded_model is None:
        if not MODEL_PATH.exists():
            raise ModelNotAvailableError("No model at " + str(MODEL_PATH))
        _loaded_model = joblib.load(MODEL_PATH)
    return _loaded_model


def load_de_model():
    global _loaded_de_model
    if _loaded_de_model is None:
        if not DE_MODEL_PATH.exists():
            raise ModelNotAvailableError("No model at " + str(DE_MODEL_PATH))
        _loaded_de_model = joblib.load(DE_MODEL_PATH)
    return _loaded_de_model


def build_snippet_texts(snippets):
    """Return one text per snippet: the snippet plus CONTEXT_SNIPPETS neighbours on each side."""
    texts = []
    for index in range(len(snippets)):
        first_index = max(0, index - CONTEXT_SNIPPETS)
        last_index = min(len(snippets) - 1, index + CONTEXT_SNIPPETS)

        window_parts = []
        for window_index in range(first_index, last_index + 1):
            window_parts.append(caption_text.normalize_caption_text(snippets[window_index]["text"]))
        texts.append(" ".join(window_parts))
    return texts


def build_causal_right_text(snippets, index, lookahead_snippets=RIGHT_LOOKAHEAD_SNIPPETS):
    """Return snippet text plus lookahead_snippets following neighbours (no past context)."""
    last_index = min(len(snippets) - 1, index + lookahead_snippets)
    window_parts = []
    for window_index in range(index, last_index + 1):
        window_parts.append(caption_text.normalize_caption_text(snippets[window_index]["text"]))
    return " ".join(window_parts)


def _score_compact_bundle(snippets, model, chapters=None, video_duration=None):
    """Score snippets using a v8 compact model dict with exact rounded weights."""
    texts = build_snippet_texts(snippets)
    vec = model["vectorizer"]
    tfidf_coef = model["tfidf_coef"]
    intercept = float(model["intercept"])

    X_tfidf = vec.transform(texts)
    logits = X_tfidf.dot(tfidf_coef) + intercept

    anchor_hits = keyword_detector.find_anchor_hits(snippets)
    use_extra = bool(model.get("use_extra_features", False))
    extra_weights = model.get("extra_weights") or {}
    causal_extra_rows = None

    if use_extra:
        prox_mode = model.get("prox_after_intro_mode", "v8")
        transition_indices = keyword_detector.find_transition_indices(snippets) if prox_mode == "gated" else None
        extra_rows = extra_features.compute_extra_features(
            snippets,
            anchor_hits,
            chapters=chapters,
            video_duration=video_duration,
            causal=False,
            prox_mode=prox_mode,
            transition_indices=transition_indices,
        )
        causal_extra_rows = extra_features.compute_extra_features(
            snippets, anchor_hits, chapters=chapters, video_duration=video_duration, causal=True
        )
        weight_vec = numpy.asarray(
            [float(extra_weights.get(name, 0.0)) for name in extra_features.EXTRA_FEATURE_NAMES],
            dtype=numpy.float64,
        )
        logits = logits + numpy.asarray(extra_rows, dtype=numpy.float64).dot(weight_vec)

    probabilities = [1.0 / (1.0 + math.exp(-float(val))) for val in logits]
    effective_lookahead = min(
        int(model.get("right_lookahead_snippets", RIGHT_LOOKAHEAD_SNIPPETS)),
        int(model.get("context_snippets", CONTEXT_SNIPPETS)),
    )

    def score_right_edge(snippet_index):
        right_text = build_causal_right_text(snippets, snippet_index, effective_lookahead)
        x_row = vec.transform([right_text])
        logit = float(x_row.dot(tfidf_coef)[0]) + intercept
        if use_extra:
            row = causal_extra_rows[snippet_index]
            for i, name in enumerate(extra_features.EXTRA_FEATURE_NAMES):
                logit += row[i] * float(extra_weights.get(name, 0.0))
        return 1.0 / (1.0 + math.exp(-logit))

    return probabilities, score_right_edge, anchor_hits


def detect_segments_with_model(snippets, model, chapters=None, video_duration=None):
    """Detect sponsor segments using either a v8 compact model dict or a legacy Pipeline/FakeModel."""
    if len(snippets) == 0:
        return []

    # Legacy sklearn Pipeline or FakeModel (used in unit tests and --english-test-split).
    if not isinstance(model, dict):
        texts = build_snippet_texts(snippets)
        probabilities = model.predict_proba(texts)
        effective_lookahead = min(RIGHT_LOOKAHEAD_SNIPPETS, CONTEXT_SNIPPETS)

        def score_right_edge(snippet_index):
            right_text = build_causal_right_text(snippets, snippet_index, effective_lookahead)
            return model.predict_proba([right_text])[0][1]

        segments = segment_merging.segments_from_probabilities(
            snippets,
            probabilities,
            SPONSOR_THRESHOLD,
            MAX_GAP_SECONDS,
            MIN_SEGMENT_SECONDS,
            END_OFFSET_SECONDS,
            max_snippet_duration=segment_merging.MAX_SNIPPET_DURATION_SECONDS,
            right_edge_score_fn=score_right_edge,
            right_trim_threshold=RIGHT_TRIM_THRESHOLD,
            right_trim_max_steps=RIGHT_TRIM_MAX_STEPS,
        )
        if USE_ANCHOR_BOUNDARIES:
            segments = anchor_boundaries.adjust_segments_with_anchors(
                snippets, segments, keyword_detector.find_anchor_hits(snippets)
            )
        if chapters:
            ch_segs = chapter_detector.sponsor_segments_from_chapters(chapters, snippets=snippets)
            segments = chapter_detector.merge_chapter_and_detected_segments(ch_segs, segments)
        return segments

    probabilities, score_right_edge, anchor_hits = _score_compact_bundle(
        snippets, model, chapters=chapters, video_duration=video_duration
    )
    decoder = model.get("decoder", "anchors")
    end_offset = float(model.get("end_offset_seconds", END_OFFSET_SECONDS))
    right_trim_threshold = float(model.get("right_trim_threshold", RIGHT_TRIM_THRESHOLD))
    right_trim_max_steps = int(model.get("right_trim_max_steps", RIGHT_TRIM_MAX_STEPS))
    max_snippet_duration = float(model.get("max_snippet_duration", segment_merging.MAX_SNIPPET_DURATION_SECONDS))

    if decoder == "hmm":
        segments = hmm_decoder.viterbi_decode_segments(
            snippets,
            probabilities,
            model["hmm_params"],
            end_offset_seconds=end_offset,
            max_snippet_duration=max_snippet_duration,
            right_edge_score_fn=score_right_edge,
            right_trim_threshold=right_trim_threshold,
            right_trim_max_steps=right_trim_max_steps,
        )
    else:
        prob_pairs = [[1.0 - p, p] for p in probabilities]
        segments = segment_merging.segments_from_probabilities(
            snippets,
            prob_pairs,
            float(model.get("threshold", SPONSOR_THRESHOLD)),
            float(model.get("max_gap_seconds", MAX_GAP_SECONDS)),
            float(model.get("min_segment_seconds", MIN_SEGMENT_SECONDS)),
            end_offset,
            max_snippet_duration=max_snippet_duration,
            right_edge_score_fn=score_right_edge,
            right_trim_threshold=right_trim_threshold,
            right_trim_max_steps=right_trim_max_steps,
        )
        if decoder == "anchors" and model.get("use_anchor_boundaries", True):
            segments = anchor_boundaries.adjust_segments_with_anchors(snippets, segments, anchor_hits)

    segments = apply_cta_cap(snippets, segments, anchor_hits, model)

    if model.get("use_chapters", True) and chapters:
        ch_offset = float(model.get("chapter_end_offset", chapter_detector.DEFAULT_CHAPTER_END_OFFSET_SECONDS))
        ch_segs = chapter_detector.sponsor_segments_from_chapters(
            chapters, snippets=snippets, end_offset_seconds=ch_offset
        )
        segments = chapter_detector.merge_chapter_and_detected_segments(ch_segs, segments)
    return segments


def apply_cta_cap(snippets, segments, anchor_hits, model):
    """ml-v9 structural guard (anchor_boundaries.cap_segments_after_cta); no-op for models without it."""
    cap_seconds = model.get("cta_cap_seconds")
    transition_cut = model.get("transition_cut", "off")
    early_pause_cut = model.get("early_pause_cut_seconds")
    if cap_seconds is None and transition_cut == "off" and early_pause_cut is None:
        return segments
    transition_indices = None
    if transition_cut != "off":
        transition_indices = keyword_detector.find_transition_indices(snippets)
    return anchor_boundaries.cap_segments_after_cta(
        snippets,
        segments,
        anchor_hits,
        None if cap_seconds is None else float(cap_seconds),
        max_after_cta_early_seconds=model.get("cta_cap_early_seconds"),
        transition_indices=transition_indices,
        transition_cut=transition_cut,
        early_pause_cut_seconds=None if early_pause_cut is None else float(early_pause_cut),
    )


def detect_segments(snippets, chapters=None, video_duration=None):
    """Return a list of {"start": seconds, "end": seconds} sponsor segments (English ML model)."""
    if len(snippets) == 0:
        return []
    model = load_model()
    return detect_segments_with_model(snippets, model, chapters=chapters, video_duration=video_duration)


def detect_de_segments(snippets, chapters=None, video_duration=None):
    """Return a list of {"start": seconds, "end": seconds} sponsor segments (German ML model)."""
    if len(snippets) == 0:
        return []
    model = load_de_model()
    return detect_segments_with_model(snippets, model, chapters=chapters, video_duration=video_duration)
