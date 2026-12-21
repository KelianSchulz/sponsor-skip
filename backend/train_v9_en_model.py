"""Train and export the v9 English model (ml-v9) while leaving ml-de-v8 untouched.

Usage (from backend/):
    python train_v9_en_model.py

Training data (verified disjoint from all eval/calib/test folders via check_splits):
  - data/videos (78 own EN, weight 1.0)
  - data/external/videos_en (2,306 normalized EN, weight 1.0)
  - data/browser_train/en (25 English browser-format videos, weight 4.0; also used to
    learn the 2-state HMM transition matrix directly on browser caption cadence)

Architecture selected strictly on validation by validate_v9_en.py:
  - Compact two-stage refitted TF-IDF + 8 extra features with gated prox_after_intro
    (stops after CTA cluster or transition phrase)
  - 2-state HMM + Viterbi decoder (emission_scale=0.75, prior_offset=0.0,
    end_offset_seconds=1.0, right_trim_threshold=0.30, right_trim_max_steps=2)
  - Early-sponsor (< 30 s) speech-pause / [Music] guard (early_pause_cut_seconds=4.5)
  - Direct YouTube sponsor chapter boundaries (chapter_end_offset=1.0)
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
import validate_v9_en

DATA_DIR = Path(__file__).parent / "data"
BROWSER_EN_WEIGHT = 4.0


def train_and_save_en():
    t0 = time.monotonic()
    check_splits.check_splits(DATA_DIR)
    print("check_splits.py OK")

    own_en = train_model.load_videos(DATA_DIR / "videos")
    ext_en = train_model.remove_duplicate_videos(train_model.load_videos(DATA_DIR / "external" / "videos_en"), own_en)
    browser_en = train_model.load_videos(DATA_DIR / "browser_train" / "en")
    assert len(browser_en) >= 10, f"Expected >= 10 English browser training videos, got {len(browser_en)}"

    videos_with_weights = (
        [(v, 1.0) for v in own_en]
        + [(v, 1.0) for v in ext_en]
        + [(v, BROWSER_EN_WEIGHT) for v in browser_en]
    )
    print(
        f"Training {ml_detector.METHOD_NAME} on {len(own_en)} own + {len(ext_en)} external "
        f"+ {len(browser_en)} browser EN (weight {BROWSER_EN_WEIGHT}x)..."
    )

    en_texts, en_labels, en_w, en_ex = validate_v9_en.build_mixture_arrays(videos_with_weights, "gated")
    en_vocab = validate_step3.select_compact_vocabulary(
        en_texts, en_labels, en_w, max_discriminative=65000, max_frequent=15000, C=1.0
    )
    en_vec, en_X = validate_step3.build_compact_vectorizer_and_matrix(en_texts, en_vocab)
    en_core = validate_step3.fit_from_precomputed_tfidf(en_vec, en_X, en_labels, en_w, extra_matrix=en_ex, C=1.0)

    en_hmm = hmm_decoder.learn_hmm_parameters(browser_en)
    en_hmm["emission_scale"] = 0.75
    en_hmm["prior_offset"] = 0.0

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
        "min_segment_seconds": en_hmm["min_segment_seconds"],
        "max_snippet_duration": segment_merging.MAX_SNIPPET_DURATION_SECONDS,
        "right_lookahead_snippets": ml_detector.RIGHT_LOOKAHEAD_SNIPPETS,
        "right_trim_threshold": 0.30,
        "right_trim_max_steps": ml_detector.RIGHT_TRIM_MAX_STEPS,
        "end_offset_seconds": 1.0,
        "use_extra_features": True,
        "extra_weights": en_core["extra_weights"],
        "prox_after_intro_mode": "gated",
        "decoder": "hmm",
        "use_anchor_boundaries": False,
        "hmm_params": en_hmm,
        "cta_cap_seconds": 11.0,
        "cta_cap_early_seconds": None,
        "transition_cut": "off",
        "early_pause_cut_seconds": 4.5,
        "use_chapters": True,
        "chapter_end_offset": 1.0,
    }

    ml_detector.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(en_bundle, ml_detector.MODEL_PATH, compress=3)
    en_feat_count, en_json_mb = export_ml_json.export_model(
        ml_detector.MODEL_PATH, export_ml_json.DEFAULT_OUTPUT_PATH, min_abs_coef=0.0
    )

    de_json_path = export_ml_json.DEFAULT_DE_OUTPUT_PATH
    assert de_json_path.exists(), f"Missing untouched German browser model: {de_json_path}"
    de_json_mb = de_json_path.stat().st_size / (1024 * 1024)
    total_mb = en_json_mb + de_json_mb

    print(
        f"Saved {ml_detector.MODEL_PATH.name} and {export_ml_json.DEFAULT_OUTPUT_PATH.name} "
        f"({en_feat_count} features, {en_json_mb:.2f} MB)"
    )
    print(f"  extra_weights={en_core['extra_weights']}")
    print(f"  hmm_params={en_hmm}")
    print(
        f"Combined browser JSON models: {en_json_mb:.2f} MB (EN) + {de_json_mb:.2f} MB (DE untouched) "
        f"= {total_mb:.2f} MB (limit: 10.00 MB) in {time.monotonic() - t0:.1f}s"
    )
    assert total_mb < 10.0, f"Combined model JSON size {total_mb:.2f} MB exceeds 10 MB limit!"


if __name__ == "__main__":
    train_and_save_en()
