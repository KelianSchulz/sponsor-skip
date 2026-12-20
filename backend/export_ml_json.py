"""Export the trained scikit-learn ml model to a compact JSON file for the browser extension.

Usage (from backend/ or repo root):
    python backend/export_ml_json.py
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy

import ml_detector
import segment_merging

DEFAULT_MODEL_PATH = ml_detector.MODEL_PATH
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent.parent / "extension" / "models" / (ml_detector.METHOD_NAME + ".json")
# ml-v7 is trained on ~4x more snippets than ml-v6 (2306 external videos), so it has
# 2.4 M instead of 0.6 M terms; 0.33 keeps the browser file under 5 MB (ml-v6 used 0.07).
DEFAULT_MIN_ABS_COEF = 0.33


def export_model(model_path, output_path, min_abs_coef=DEFAULT_MIN_ABS_COEF):
    """Export TfidfVectorizer + LogisticRegression to compact JSON under ~5 MB."""
    pipeline = joblib.load(model_path)
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]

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
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--min-abs-coef", type=float, default=DEFAULT_MIN_ABS_COEF)
    args = parser.parse_args()

    feature_count, size_mb = export_model(args.model, args.output, args.min_abs_coef)
    print(f"Exported {feature_count} features to {args.output} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
