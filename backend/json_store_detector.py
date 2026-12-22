from __future__ import annotations

"""Pure-stdlib JSON model detector mirroring extension/detector.js and store_detector.py.

Why: lets Python callers (including macOS stock /usr/bin/python3 without numpy,
scikit-learn, or joblib) run the exact same exported browser JSON models
(ml-v9.json and ml-de-v8.json) with bit-exact parity against store_detector.py
and extension/detector.js.
"""

import json
import math
from pathlib import Path
import re

import anchor_boundaries
import caption_text
import chapter_detector
import extra_features
import hmm_decoder
import keyword_detector
import segment_merging

ROOT_DIR = Path(__file__).resolve().parent.parent
EN_JSON_MODEL_PATH = ROOT_DIR / "extension" / "models" / "ml-v9.json"
DE_JSON_MODEL_PATH = ROOT_DIR / "extension" / "models" / "ml-de-v8.json"

EN_METHOD_NAME = "ml-v9"
DE_METHOD_NAME = "ml-de-v8"

DEFAULT_CONTEXT_SNIPPETS = 2
DEFAULT_SPONSOR_THRESHOLD = 0.5
DEFAULT_MAX_GAP_SECONDS = 10.0
DEFAULT_MIN_SEGMENT_SECONDS = 10.0
DEFAULT_RIGHT_LOOKAHEAD_SNIPPETS = 1
DEFAULT_RIGHT_TRIM_THRESHOLD = 0.30
DEFAULT_RIGHT_TRIM_MAX_STEPS = 2
DEFAULT_END_OFFSET_SECONDS = 2.0

# Matches scikit-learn TfidfVectorizer's default token_pattern = r"(?u)\b\w\w+\b".
TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")

# Cache keyed by resolved Path so monkeypatching model paths in tests never reads stale data.
_MODEL_CACHE: dict[Path, dict] = {}


def _normalize_language(language: str) -> str:
    return (language or "").split("-")[0].lower()


def _model_path_for_language(language: str) -> Path | None:
    lang = _normalize_language(language)
    if lang == "en":
        return EN_JSON_MODEL_PATH
    if lang == "de":
        return DE_JSON_MODEL_PATH
    return None


def _model_is_available(model_path: Path) -> bool:
    return model_path in _MODEL_CACHE or model_path.exists()


def load_json_model(language: str) -> dict:
    """Lazy-load and cache the exported JSON model for 'en' or 'de'."""
    model_path = _model_path_for_language(language)
    if model_path is None:
        raise FileNotFoundError("No JSON model configured for language: " + str(language))
    if model_path in _MODEL_CACHE:
        return _MODEL_CACHE[model_path]
    if not model_path.exists():
        raise FileNotFoundError("JSON model not found at " + str(model_path))
    with model_path.open("r", encoding="utf-8") as handle:
        model = json.load(handle)
    _MODEL_CACHE[model_path] = model
    return model


def choose_method_name(language: str) -> str:
    """Return the detector method name selected for the given language."""
    lang = _normalize_language(language)
    if lang == "en" and _model_is_available(EN_JSON_MODEL_PATH):
        return EN_METHOD_NAME
    if lang == "de" and _model_is_available(DE_JSON_MODEL_PATH):
        return DE_METHOD_NAME
    return keyword_detector.METHOD_NAME


def tokenize_like_sklearn(text: str) -> list[str]:
    """Tokenize text identically to sklearn TfidfVectorizer (lowercase, >=2 word chars)."""
    return TOKEN_RE.findall((text or "").lower())


def score_tfidf_logit(text: str, model: dict) -> float:
    """Compute the L2-normalized TF-IDF linear logit plus model intercept."""
    intercept = float(model["intercept"])
    tokens = tokenize_like_sklearn(text)
    if len(tokens) == 0:
        return intercept

    features = model["features"]
    term_counts: dict[str, int] = {}
    token_count = len(tokens)
    for index in range(token_count):
        unigram = tokens[index]
        if unigram in features:
            term_counts[unigram] = term_counts.get(unigram, 0) + 1
        if index + 1 < token_count:
            bigram = unigram + " " + tokens[index + 1]
            if bigram in features:
                term_counts[bigram] = term_counts.get(bigram, 0) + 1

    norm_sq = 0.0
    weighted_sum = 0.0
    for term, count in term_counts.items():
        idf, coef = features[term]
        tfidf = count * float(idf)
        norm_sq += tfidf * tfidf
        weighted_sum += tfidf * float(coef)

    norm = math.sqrt(norm_sq) if norm_sq > 0.0 else 1.0
    return weighted_sum / norm + intercept


def score_snippet_prob(text: str, model: dict, extra_row=None) -> float:
    """Return sponsor probability for one snippet text and optional extra feature row."""
    logit = score_tfidf_logit(text, model)
    extra_weights = model.get("extra_weights")
    if extra_row is not None and extra_weights:
        for index in range(len(extra_features.EXTRA_FEATURE_NAMES)):
            name = extra_features.EXTRA_FEATURE_NAMES[index]
            logit += extra_row[index] * float(extra_weights.get(name, 0.0))
    # Avoid OverflowError on extreme negative synthetic logits while matching IEEE 754 sigmoid.
    if logit < -709.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-logit))


def build_snippet_texts(snippets, context_snippets: int = DEFAULT_CONTEXT_SNIPPETS) -> list[str]:
    """Return one normalized text per snippet including context_snippets neighbours on each side."""
    texts: list[str] = []
    snippet_count = len(snippets)
    for index in range(snippet_count):
        first_index = max(0, index - context_snippets)
        last_index = min(snippet_count - 1, index + context_snippets)
        window_parts: list[str] = []
        for window_index in range(first_index, last_index + 1):
            window_parts.append(caption_text.normalize_caption_text(snippets[window_index]["text"]))
        texts.append(" ".join(window_parts))
    return texts


def build_causal_right_text(
    snippets, index: int, lookahead_snippets: int = DEFAULT_RIGHT_LOOKAHEAD_SNIPPETS
) -> str:
    """Return normalized snippet text plus lookahead_snippets following neighbours (no past context)."""
    last_index = min(len(snippets) - 1, index + lookahead_snippets)
    window_parts: list[str] = []
    for window_index in range(index, last_index + 1):
        window_parts.append(caption_text.normalize_caption_text(snippets[window_index]["text"]))
    return " ".join(window_parts)


def detect_segments_with_json_model(
    snippets, model: dict, chapters=None, video_duration=None
) -> list[dict]:
    """Detect sponsor segments using an exported JSON model (parity with ml_detector and detector.js)."""
    if not snippets or not model or not model.get("features"):
        return []

    context_snippets = int(model.get("context_snippets", DEFAULT_CONTEXT_SNIPPETS))
    texts = build_snippet_texts(snippets, context_snippets=context_snippets)
    anchor_hits = keyword_detector.find_anchor_hits(snippets)

    use_extra = bool(model.get("use_extra_features", False)) and bool(model.get("extra_weights"))
    prox_mode = model.get("prox_after_intro_mode", "v8")
    transition_cut = model.get("transition_cut", "off")
    need_transitions = (use_extra and prox_mode == "gated") or transition_cut != "off"
    transition_indices = keyword_detector.find_transition_indices(snippets) if need_transitions else None

    extra_rows = None
    causal_extra_rows = None
    if use_extra:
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
            snippets,
            anchor_hits,
            chapters=chapters,
            video_duration=video_duration,
            causal=True,
            prox_mode=prox_mode,
            transition_indices=transition_indices,
        )

    probabilities: list[float] = []
    for index in range(len(texts)):
        extra_row = extra_rows[index] if extra_rows is not None else None
        probabilities.append(score_snippet_prob(texts[index], model, extra_row=extra_row))

    max_snippet_duration = float(model.get("max_snippet_duration", segment_merging.MAX_SNIPPET_DURATION_SECONDS))
    right_lookahead = int(model.get("right_lookahead_snippets", DEFAULT_RIGHT_LOOKAHEAD_SNIPPETS))
    effective_lookahead = min(right_lookahead, context_snippets)
    right_trim_threshold = float(model.get("right_trim_threshold", DEFAULT_RIGHT_TRIM_THRESHOLD))
    right_trim_max_steps = int(model.get("right_trim_max_steps", DEFAULT_RIGHT_TRIM_MAX_STEPS))
    end_offset = float(model.get("end_offset_seconds", DEFAULT_END_OFFSET_SECONDS))

    def score_right_edge(snippet_index: int) -> float:
        right_text = build_causal_right_text(snippets, snippet_index, lookahead_snippets=effective_lookahead)
        causal_row = causal_extra_rows[snippet_index] if causal_extra_rows is not None else None
        return score_snippet_prob(right_text, model, extra_row=causal_row)

    decoder = model.get("decoder", "anchors")
    if decoder == "hmm" and model.get("hmm_params"):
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
        prob_pairs: list[list[float]] = []
        for prob in probabilities:
            prob_pairs.append([1.0 - prob, prob])
        segments = segment_merging.segments_from_probabilities(
            snippets,
            prob_pairs,
            float(model.get("threshold", DEFAULT_SPONSOR_THRESHOLD)),
            float(model.get("max_gap_seconds", DEFAULT_MAX_GAP_SECONDS)),
            float(model.get("min_segment_seconds", DEFAULT_MIN_SEGMENT_SECONDS)),
            end_offset,
            max_snippet_duration=max_snippet_duration,
            right_edge_score_fn=score_right_edge,
            right_trim_threshold=right_trim_threshold,
            right_trim_max_steps=right_trim_max_steps,
        )
        if decoder == "anchors" and model.get("use_anchor_boundaries", True):
            segments = anchor_boundaries.adjust_segments_with_anchors(snippets, segments, anchor_hits)

    cap_seconds = model.get("cta_cap_seconds")
    early_pause_cut = model.get("early_pause_cut_seconds")
    if cap_seconds is not None or transition_cut != "off" or early_pause_cut is not None:
        cap_early_seconds = model.get("cta_cap_early_seconds")
        segments = anchor_boundaries.cap_segments_after_cta(
            snippets,
            segments,
            anchor_hits,
            None if cap_seconds is None else float(cap_seconds),
            max_after_cta_early_seconds=None if cap_early_seconds is None else float(cap_early_seconds),
            transition_indices=transition_indices,
            transition_cut=transition_cut,
            early_pause_cut_seconds=None if early_pause_cut is None else float(early_pause_cut),
        )

    if model.get("use_chapters", True) and chapters:
        ch_offset = float(model.get("chapter_end_offset", chapter_detector.DEFAULT_CHAPTER_END_OFFSET_SECONDS))
        ch_segs = chapter_detector.sponsor_segments_from_chapters(
            chapters, snippets=snippets, end_offset_seconds=ch_offset
        )
        segments = chapter_detector.merge_chapter_and_detected_segments(ch_segs, segments)
    return segments


def detect_with_method(snippets, language: str, chapters=None, video_duration=None) -> dict:
    """Route detection by language and return {'method': method_name, 'segments': segments}."""
    lang = _normalize_language(language)
    if lang == "en" and _model_is_available(EN_JSON_MODEL_PATH):
        model = load_json_model("en")
        method_name = str(model.get("method") or EN_METHOD_NAME)
        segments = detect_segments_with_json_model(
            snippets, model, chapters=chapters, video_duration=video_duration
        )
        return {"method": method_name, "segments": segments}
    if lang == "de" and _model_is_available(DE_JSON_MODEL_PATH):
        model = load_json_model("de")
        method_name = str(model.get("method") or DE_METHOD_NAME)
        segments = detect_segments_with_json_model(
            snippets, model, chapters=chapters, video_duration=video_duration
        )
        return {"method": method_name, "segments": segments}

    segments = keyword_detector.detect_segments(snippets, chapters=chapters, video_duration=video_duration)
    return {"method": keyword_detector.METHOD_NAME, "segments": segments}


def detect_segments(snippets, language: str, chapters=None, video_duration=None) -> list[dict]:
    """Return a list of {'start': seconds, 'end': seconds} sponsor segments."""
    return detect_with_method(snippets, language, chapters=chapters, video_duration=video_duration)["segments"]
