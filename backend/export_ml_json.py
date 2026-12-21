"""Export trained v8 compact models (ml-v8 and ml-de-v8) to JSON for the browser extension.

Because v8 models are refitted on their exact compact vocabulary with 5/6-decimal
rounded idf/coef values, 100% of the vocabulary is exported (min_abs_coef = 0.0),
guaranteeing exact Python <-> JavaScript L2 norm, probability, and segment parity.

Usage (from backend/ or repo root):
    python backend/export_ml_json.py
"""

import argparse
import json
from pathlib import Path

import joblib

import ml_detector
import segment_merging

EXTENSION_MODELS_DIR = Path(__file__).resolve().parent.parent / "extension" / "models"
DEFAULT_MODEL_PATH = ml_detector.MODEL_PATH
DEFAULT_OUTPUT_PATH = EXTENSION_MODELS_DIR / (ml_detector.METHOD_NAME + ".json")
DEFAULT_DE_MODEL_PATH = ml_detector.DE_MODEL_PATH
DEFAULT_DE_OUTPUT_PATH = EXTENSION_MODELS_DIR / (ml_detector.DE_METHOD_NAME + ".json")
DEFAULT_MIN_ABS_COEF = 0.0


def export_model(model_path, output_path, min_abs_coef=DEFAULT_MIN_ABS_COEF):
    """Export a v8 compact model dict (or legacy sklearn Pipeline) to compact JSON."""
    loaded = joblib.load(model_path)

    if isinstance(loaded, dict) and "vectorizer" in loaded:
        vectorizer = loaded["vectorizer"]
        coefs = loaded["tfidf_coef"]
        idf = vectorizer.idf_
        vocabulary = vectorizer.vocabulary_

        features = {}
        for term, index in vocabulary.items():
            coef = float(coefs[index])
            if abs(coef) < min_abs_coef:
                continue
            features[term] = [round(float(idf[index]), 5), round(coef, 5)]

        payload = {
            "method": loaded["method"],
            "language": loaded.get("language", "en"),
            "version": int(loaded.get("version", ml_detector.DETECTOR_VERSION)),
            "intercept": round(float(loaded["intercept"]), 6),
            "threshold": float(loaded.get("threshold", ml_detector.SPONSOR_THRESHOLD)),
            "context_snippets": int(loaded.get("context_snippets", ml_detector.CONTEXT_SNIPPETS)),
            "max_gap_seconds": float(loaded.get("max_gap_seconds", ml_detector.MAX_GAP_SECONDS)),
            "min_segment_seconds": float(loaded.get("min_segment_seconds", ml_detector.MIN_SEGMENT_SECONDS)),
            "max_snippet_duration": float(
                loaded.get("max_snippet_duration", segment_merging.MAX_SNIPPET_DURATION_SECONDS)
            ),
            "right_lookahead_snippets": int(
                loaded.get("right_lookahead_snippets", ml_detector.RIGHT_LOOKAHEAD_SNIPPETS)
            ),
            "right_trim_threshold": float(loaded.get("right_trim_threshold", ml_detector.RIGHT_TRIM_THRESHOLD)),
            "right_trim_max_steps": int(loaded.get("right_trim_max_steps", ml_detector.RIGHT_TRIM_MAX_STEPS)),
            "end_offset_seconds": float(loaded.get("end_offset_seconds", ml_detector.END_OFFSET_SECONDS)),
            "use_extra_features": bool(loaded.get("use_extra_features", False)),
            "extra_weights": loaded.get("extra_weights"),
            "decoder": loaded.get("decoder", "anchors"),
            "use_anchor_boundaries": bool(loaded.get("use_anchor_boundaries", True)),
            "hmm_params": loaded.get("hmm_params"),
            "use_chapters": bool(loaded.get("use_chapters", True)),
            "chapter_end_offset": float(loaded.get("chapter_end_offset", 1.0)),
            "min_abs_coef": min_abs_coef,
            "features": features,
        }
        # Only include v9 English guard/prox fields when set, keeping ml-de-v8.json identical.
        for optional_key in (
            "prox_after_intro_mode",
            "cta_cap_seconds",
            "cta_cap_early_seconds",
            "transition_cut",
            "early_pause_cut_seconds",
        ):
            if loaded.get(optional_key) is not None:
                payload[optional_key] = loaded[optional_key]
    else:
        vectorizer = loaded.named_steps["tfidf"]
        classifier = loaded.named_steps["classifier"]
        coefs = classifier.coef_[0]
        idf = vectorizer.idf_
        vocabulary = vectorizer.vocabulary_
        features = {}
        for term, index in vocabulary.items():
            coef = float(coefs[index])
            if abs(coef) < min_abs_coef:
                continue
            features[term] = [round(float(idf[index]), 5), round(coef, 5)]
        payload = {
            "method": ml_detector.METHOD_NAME,
            "version": ml_detector.DETECTOR_VERSION,
            "intercept": round(float(classifier.intercept_[0]), 6),
            "threshold": ml_detector.SPONSOR_THRESHOLD,
            "context_snippets": ml_detector.CONTEXT_SNIPPETS,
            "max_gap_seconds": ml_detector.MAX_GAP_SECONDS,
            "min_segment_seconds": ml_detector.MIN_SEGMENT_SECONDS,
            "max_snippet_duration": segment_merging.MAX_SNIPPET_DURATION_SECONDS,
            "right_lookahead_snippets": ml_detector.RIGHT_LOOKAHEAD_SNIPPETS,
            "right_trim_threshold": ml_detector.RIGHT_TRIM_THRESHOLD,
            "right_trim_max_steps": ml_detector.RIGHT_TRIM_MAX_STEPS,
            "end_offset_seconds": ml_detector.END_OFFSET_SECONDS,
            "use_anchor_boundaries": ml_detector.USE_ANCHOR_BOUNDARIES,
            "min_abs_coef": min_abs_coef,
            "features": features,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    output_path.write_text(text, encoding="utf-8")
    size_mb = len(text.encode("utf-8")) / (1024 * 1024)
    return len(features), size_mb


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--min-abs-coef", type=float, default=DEFAULT_MIN_ABS_COEF)
    args = parser.parse_args()

    if args.model is not None:
        out = args.output or DEFAULT_OUTPUT_PATH
        count, size_mb = export_model(args.model, out, args.min_abs_coef)
        print(f"Exported {count} features to {out} ({size_mb:.2f} MB)")
        return

    total_mb = 0.0
    for model_path, out_path in [(DEFAULT_MODEL_PATH, DEFAULT_OUTPUT_PATH), (DEFAULT_DE_MODEL_PATH, DEFAULT_DE_OUTPUT_PATH)]:
        if model_path.exists():
            count, size_mb = export_model(model_path, out_path, args.min_abs_coef)
            total_mb += size_mb
            print(f"Exported {count} features to {out_path} ({size_mb:.2f} MB)")
    print(f"Combined browser model JSON size: {total_mb:.2f} MB")


if __name__ == "__main__":
    main()
