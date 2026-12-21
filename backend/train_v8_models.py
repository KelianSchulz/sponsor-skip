"""Train and export the final v8 English (ml-v8) and German (ml-de-v8) models.

Usage (from backend/):
    python train_v8_models.py

Training sets (verified disjoint from all eval/test/calib folders via check_splits):
  - ml-v8 (EN): data/videos (78 own) + data/external/videos_en (2,306 normalized)
  - ml-de-v8 (DE): data/browser_train/de (134 German browser-format videos)

Hyperparameters and architecture choices come directly from validate_step3.py
(validation-only ablation, never touching live_test, de_ext, or EN test split).
"""

from pathlib import Path
import time

import joblib

import check_splits
import export_ml_json
import hmm_decoder
import ml_detector
import segment_merging
import train_model
import validate_step3

DATA_DIR = Path(__file__).parent / "data"


def train_and_save_all():
    t0 = time.monotonic()
    # Hard leakage guard: abort if any video appears in more than one folder/role.
    check_splits.check_splits(DATA_DIR)
    print("check_splits.py OK")

    # 1. German model (ml-de-v8): C=2.0, hard_neg_weight=1.0, TF-IDF only, 2-state HMM Viterbi + direct chapters.
    de_videos = train_model.load_videos(DATA_DIR / "browser_train" / "de")
    print(f"\nTraining {ml_detector.DE_METHOD_NAME} on {len(de_videos)} DE browser videos...")
    de_texts, de_labels, de_w, _ = validate_step3.build_training_arrays(
        de_videos, include_extra=False, hard_neg_weight=1.0
    )
    de_vocab = validate_step3.select_compact_vocabulary(
        de_texts, de_labels, de_w, max_discriminative=50000, max_frequent=15000, C=2.0
    )
    de_vec, de_X = validate_step3.build_compact_vectorizer_and_matrix(de_texts, de_vocab)
    de_core = validate_step3.fit_from_precomputed_tfidf(de_vec, de_X, de_labels, de_w, extra_matrix=None, C=2.0)
    de_hmm = hmm_decoder.learn_hmm_parameters(de_videos)
    de_hmm["emission_scale"] = 1.0
    de_hmm["prior_offset"] = -0.4

    de_bundle = {
        "method": ml_detector.DE_METHOD_NAME,
        "language": "de",
        "version": ml_detector.DETECTOR_VERSION,
        "vectorizer": de_core["vectorizer"],
        "tfidf_coef": de_core["tfidf_coef"],
        "intercept": de_core["intercept"],
        "threshold": 0.5,
        "context_snippets": ml_detector.CONTEXT_SNIPPETS,
        "max_gap_seconds": ml_detector.MAX_GAP_SECONDS,
        "min_segment_seconds": de_hmm["min_segment_seconds"],
        "max_snippet_duration": segment_merging.MAX_SNIPPET_DURATION_SECONDS,
        "right_lookahead_snippets": ml_detector.RIGHT_LOOKAHEAD_SNIPPETS,
        "right_trim_threshold": 0.30,
        "right_trim_max_steps": ml_detector.RIGHT_TRIM_MAX_STEPS,
        "end_offset_seconds": 2.0,
        "use_extra_features": False,
        "extra_weights": None,
        "decoder": "hmm",
        "use_anchor_boundaries": False,
        "hmm_params": de_hmm,
        "use_chapters": True,
        "chapter_end_offset": 1.0,
    }
    ml_detector.DE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(de_bundle, ml_detector.DE_MODEL_PATH, compress=3)
    de_feat_count, de_json_mb = export_ml_json.export_model(
        ml_detector.DE_MODEL_PATH, export_ml_json.DEFAULT_DE_OUTPUT_PATH, min_abs_coef=0.0
    )
    print(
        f"Saved {ml_detector.DE_MODEL_PATH.name} and {export_ml_json.DEFAULT_DE_OUTPUT_PATH.name} "
        f"({de_feat_count} features, {de_json_mb:.2f} MB, hmm={de_hmm})"
    )

    # 2. English model (ml-v8): C=1.0, hard_neg_weight=1.0, TF-IDF + 8 extra features, anchors + direct chapters.
    own_en = train_model.load_videos(DATA_DIR / "videos")
    ext_en = train_model.remove_duplicate_videos(train_model.load_videos(DATA_DIR / "external" / "videos_en"), own_en)
    en_videos = own_en + ext_en
    print(f"\nTraining {ml_detector.METHOD_NAME} on {len(en_videos)} EN videos ({len(own_en)} own + {len(ext_en)} external)...")
    en_texts, en_labels, en_w, en_ex = validate_step3.build_training_arrays(
        en_videos, include_extra=True, hard_neg_weight=1.0
    )
    en_vocab = validate_step3.select_compact_vocabulary(
        en_texts, en_labels, en_w, max_discriminative=65000, max_frequent=15000, C=1.0
    )
    en_vec, en_X = validate_step3.build_compact_vectorizer_and_matrix(en_texts, en_vocab)
    en_core = validate_step3.fit_from_precomputed_tfidf(en_vec, en_X, en_labels, en_w, extra_matrix=en_ex, C=1.0)

    en_bundle = {
        "method": ml_detector.METHOD_NAME,
        "language": "en",
        "version": ml_detector.DETECTOR_VERSION,
        "vectorizer": en_core["vectorizer"],
        "tfidf_coef": en_core["tfidf_coef"],
        "intercept": en_core["intercept"],
        "threshold": 0.5,
        "context_snippets": ml_detector.CONTEXT_SNIPPETS,
        "max_gap_seconds": ml_detector.MAX_GAP_SECONDS,
        "min_segment_seconds": ml_detector.MIN_SEGMENT_SECONDS,
        "max_snippet_duration": segment_merging.MAX_SNIPPET_DURATION_SECONDS,
        "right_lookahead_snippets": ml_detector.RIGHT_LOOKAHEAD_SNIPPETS,
        "right_trim_threshold": 0.30,
        "right_trim_max_steps": ml_detector.RIGHT_TRIM_MAX_STEPS,
        "end_offset_seconds": 2.0,
        "use_extra_features": True,
        "extra_weights": en_core["extra_weights"],
        "decoder": "anchors",
        "use_anchor_boundaries": True,
        "hmm_params": None,
        "use_chapters": True,
        "chapter_end_offset": 1.0,
    }
    joblib.dump(en_bundle, ml_detector.MODEL_PATH, compress=3)
    en_feat_count, en_json_mb = export_ml_json.export_model(
        ml_detector.MODEL_PATH, export_ml_json.DEFAULT_OUTPUT_PATH, min_abs_coef=0.0
    )
    print(
        f"Saved {ml_detector.MODEL_PATH.name} and {export_ml_json.DEFAULT_OUTPUT_PATH.name} "
        f"({en_feat_count} features, {en_json_mb:.2f} MB, extra_weights={en_core['extra_weights']})"
    )

    total_mb = de_json_mb + en_json_mb
    print(f"\nTotal browser JSON models size: {total_mb:.2f} MB (limit: 10.00 MB) in {time.monotonic() - t0:.1f}s")
    assert total_mb < 10.0, f"Combined model JSON size {total_mb:.2f} MB exceeds 10 MB limit!"


if __name__ == "__main__":
    train_and_save_all()
