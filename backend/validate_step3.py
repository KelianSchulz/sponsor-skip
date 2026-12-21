"""Ordered Step 3 validation experiments (3.1 -> 3.5) on validation data ONLY.

NEVER touches live_test, de_ext, or the English test split.

Validation sets:
  - DE primary (browser format): 20% val split of browser_train/de (seed 42) + live_calib DE (12) = 39
  - DE secondary: de_calib (25)
  - EN primary: EN_val (12 own validation videos) + live_calib EN (12 browser EN videos) = 24
  - EN browser subset: live_calib EN (12)

Uses two-stage refitted compact vocabulary + 5/6-decimal rounded weights so Python
and JavaScript compute identical L2 norms, logits, probabilities, and segments.
"""

import argparse
import json
import math
from pathlib import Path
import time
import warnings

import numpy
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import anchor_boundaries
import chapter_detector
import evaluate
import extra_features
import hmm_decoder
import keyword_detector
import ml_detector
import segment_merging
import train_model

DATA_DIR = Path(__file__).parent / "data"
HARD_NEGATIVE_CATEGORIES = ("selfpromo", "interaction", "outro")


def snippet_midpoint_raw(snippet):
    return float(snippet["start"]) + float(snippet["duration"]) / 2.0


def is_in_segments(seconds, segments):
    for seg in segments:
        if seg["start"] <= seconds < seg["end"]:
            return True
    return False


def build_training_arrays(videos, include_extra=False, hard_neg_weight=1.0):
    """Build (texts, labels, sample_weights, extra_matrix_or_None) for training videos."""
    texts = []
    labels = []
    weights = []
    extra_rows = []

    for video in videos:
        snippets = video["snippets"]
        if len(snippets) == 0:
            continue
        sponsor_segments = video.get("sponsor_segments") or []
        by_cat = video.get("segments_by_category") or {}
        hard_neg_segments = []
        for cat in HARD_NEGATIVE_CATEGORIES:
            hard_neg_segments.extend(by_cat.get(cat) or [])

        video_texts = ml_detector.build_snippet_texts(snippets)
        video_extra = None
        if include_extra:
            hits = keyword_detector.find_anchor_hits(snippets)
            video_extra = extra_features.compute_extra_features(
                snippets,
                hits,
                chapters=video.get("chapters"),
                video_duration=video.get("video_duration"),
            )

        for index in range(len(snippets)):
            snippet = snippets[index]
            texts.append(video_texts[index])
            if "is_sponsor" in snippet:
                is_sp = bool(snippet["is_sponsor"])
            else:
                is_sp = is_in_segments(snippet_midpoint_raw(snippet), sponsor_segments)
            labels.append(1 if is_sp else 0)
            if not is_sp and hard_neg_weight != 1.0 and len(hard_neg_segments) > 0:
                if is_in_segments(snippet_midpoint_raw(snippet), hard_neg_segments):
                    weights.append(float(hard_neg_weight))
                else:
                    weights.append(1.0)
            else:
                weights.append(1.0)
            if include_extra:
                extra_rows.append(video_extra[index])

    extra_matrix = numpy.asarray(extra_rows, dtype=numpy.float64) if include_extra else None
    return texts, labels, numpy.asarray(weights, dtype=numpy.float64), extra_matrix


def make_logreg(C=1.0):
    # sklearn 1.10 deprecates C in favor of alpha = 1/C; keep compatibility across versions.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        if C == 1.0:
            return LogisticRegression(class_weight="balanced", max_iter=1000)
        return LogisticRegression(class_weight="balanced", C=C, max_iter=1000)


def select_compact_vocabulary(texts, labels, sample_weights, max_discriminative, max_frequent, C=1.0):
    """Stage 1: fit full min_df=2 TF-IDF + LR and return compact vocab (top |coef| union top DF)."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X = vec.fit_transform(texts)
    total_vocab = len(vec.vocabulary_)
    limit = max_discriminative + max_frequent
    if total_vocab <= limit:
        return sorted(vec.vocabulary_.keys())

    clf = make_logreg(C=C)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        clf.fit(X, labels, sample_weight=sample_weights)
    names = vec.get_feature_names_out()
    abs_coefs = numpy.abs(clf.coef_[0])
    top_disc_idx = numpy.argsort(abs_coefs)[::-1][:max_discriminative]

    doc_freq = numpy.diff(X.tocsc().indptr)
    top_freq_idx = numpy.argsort(doc_freq)[::-1][:max_frequent]

    kept = set()
    for idx in top_disc_idx:
        kept.add(str(names[idx]))
    for idx in top_freq_idx:
        kept.add(str(names[idx]))
    return sorted(kept)


def fit_from_precomputed_tfidf(vec, X_tfidf, labels, sample_weights, extra_matrix=None, C=1.0):
    """Stage 2 LR fit reusing precomputed compact X_tfidf with exact 5/6-decimal rounding."""
    vocab_size = len(vec.vocabulary_)
    if extra_matrix is not None:
        X = sparse.hstack([X_tfidf, sparse.csr_matrix(extra_matrix)], format="csr")
    else:
        X = X_tfidf

    clf = make_logreg(C=C)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        clf.fit(X, labels, sample_weight=sample_weights)

    coefs = clf.coef_[0]
    rounded_tfidf_coef = numpy.round(coefs[:vocab_size], 5)
    rounded_intercept = round(float(clf.intercept_[0]), 6)
    extra_weights = None
    if extra_matrix is not None:
        extra_weights = {}
        for i, name in enumerate(extra_features.EXTRA_FEATURE_NAMES):
            extra_weights[name] = round(float(coefs[vocab_size + i]), 6)

    return {
        "vectorizer": vec,
        "tfidf_coef": rounded_tfidf_coef,
        "extra_weights": extra_weights,
        "intercept": rounded_intercept,
        "use_extra_features": extra_matrix is not None,
    }


def build_compact_vectorizer_and_matrix(texts, vocab):
    vec = TfidfVectorizer(ngram_range=(1, 2), vocabulary=vocab)
    X_tfidf = vec.fit_transform(texts)
    # Round idf_ to 5 decimals so Python and JS have identical TF-IDF L2 norms.
    vec.idf_ = numpy.round(vec.idf_, 5)
    # Recompute X_tfidf with rounded idf_ via transform() for exact consistency.
    X_tfidf = vec.transform(texts)
    return vec, X_tfidf


def precompute_val_features(vec, videos):
    """Precompute X_tfidf, causal right-edge X_tfidf, anchor hits, and extra features for validation videos."""
    pre = []
    effective_lookahead = min(ml_detector.RIGHT_LOOKAHEAD_SNIPPETS, ml_detector.CONTEXT_SNIPPETS)
    for video in videos:
        snippets = video["snippets"]
        if len(snippets) == 0:
            pre.append(None)
            continue
        texts = ml_detector.build_snippet_texts(snippets)
        X_val = vec.transform(texts)
        right_texts = [ml_detector.build_causal_right_text(snippets, i, effective_lookahead) for i in range(len(snippets))]
        X_right = vec.transform(right_texts)
        hits = keyword_detector.find_anchor_hits(snippets)
        ex = numpy.asarray(
            extra_features.compute_extra_features(
                snippets, hits, chapters=video.get("chapters"), video_duration=video.get("video_duration"), causal=False
            ),
            dtype=numpy.float64,
        )
        ex_causal = numpy.asarray(
            extra_features.compute_extra_features(
                snippets, hits, chapters=video.get("chapters"), video_duration=video.get("video_duration"), causal=True
            ),
            dtype=numpy.float64,
        )
        pre.append({"X": X_val, "X_right": X_right, "hits": hits, "ex": ex, "ex_causal": ex_causal})
    return pre


def score_precomputed(model, val_pre_list):
    """Fast exact scoring over precomputed validation features."""
    scored = []
    w_extra = None
    if model["use_extra_features"]:
        w_extra = numpy.asarray([model["extra_weights"][name] for name in extra_features.EXTRA_FEATURE_NAMES], dtype=numpy.float64)

    for item in val_pre_list:
        if item is None:
            scored.append(([], lambda _idx: 0.0, []))
            continue
        logits = item["X"].dot(model["tfidf_coef"]) + model["intercept"]
        right_logits = item["X_right"].dot(model["tfidf_coef"]) + model["intercept"]
        if w_extra is not None:
            logits = logits + item["ex"].dot(w_extra)
            right_logits = right_logits + item["ex_causal"].dot(w_extra)
        probs = [1.0 / (1.0 + math.exp(-float(v))) for v in logits]
        right_probs = [1.0 / (1.0 + math.exp(-float(v))) for v in right_logits]

        def make_right_fn(rp):
            return lambda idx: rp[idx]

        scored.append((probs, make_right_fn(right_probs), item["hits"]))
    return scored


def decode_video(
    video,
    probs,
    score_right_edge,
    hits,
    decoder="anchors",
    threshold=0.5,
    end_offset_seconds=2.0,
    right_trim_threshold=0.30,
    hmm_params=None,
    use_chapters=False,
    chapter_end_offset=1.0,
):
    snippets = video["snippets"]
    if len(snippets) == 0:
        return []

    if decoder == "hmm":
        segments = hmm_decoder.viterbi_decode_segments(
            snippets,
            probs,
            hmm_params,
            end_offset_seconds=end_offset_seconds,
            max_snippet_duration=segment_merging.MAX_SNIPPET_DURATION_SECONDS,
            right_edge_score_fn=score_right_edge,
            right_trim_threshold=right_trim_threshold,
            right_trim_max_steps=ml_detector.RIGHT_TRIM_MAX_STEPS,
        )
    else:
        prob_pairs = [[1.0 - p, p] for p in probs]
        segments = segment_merging.segments_from_probabilities(
            snippets,
            prob_pairs,
            threshold,
            ml_detector.MAX_GAP_SECONDS,
            ml_detector.MIN_SEGMENT_SECONDS,
            end_offset_seconds,
            max_snippet_duration=segment_merging.MAX_SNIPPET_DURATION_SECONDS,
            right_edge_score_fn=score_right_edge,
            right_trim_threshold=right_trim_threshold,
            right_trim_max_steps=ml_detector.RIGHT_TRIM_MAX_STEPS,
        )
        if decoder == "anchors":
            segments = anchor_boundaries.adjust_segments_with_anchors(snippets, segments, hits)

    if use_chapters:
        ch_segs = chapter_detector.sponsor_segments_from_chapters(
            video.get("chapters"),
            snippets=snippets,
            end_offset_seconds=chapter_end_offset,
        )
        segments = chapter_detector.merge_chapter_and_detected_segments(ch_segs, segments)
    return segments


def eval_precomputed(videos, scored_list, **decode_kwargs):
    results = []
    for video, (probs, score_right_edge, hits) in zip(videos, scored_list):
        segs = decode_video(video, probs, score_right_edge, hits, **decode_kwargs)
        results.append(evaluate.evaluate_video(segs, video["sponsor_segments"]))
    return evaluate.summarize(results)


def score_metric(summary):
    hit = summary["hit_share"] or 0.0
    f1 = summary["pooled_f1"] or 0.0
    return 0.5 * hit + 0.5 * f1


def passes_overshoot_guardrails(summary, max_ov10=0):
    p90 = summary["p90_overshoot_seconds"]
    ov10 = summary["videos_overshoot_over_10s"]
    if p90 is not None and p90 > 5.0:
        return False
    if ov10 > max_ov10:
        return False
    return True


def is_better_candidate(cand, baseline, min_prec_floor=0.45, tie_margin=0.005):
    """True when cand passes overshoot guardrails, respects precision, and beats baseline."""
    if not passes_overshoot_guardrails(cand, max_ov10=0):
        return False
    prec = cand["pooled_precision"] or 0.0
    if prec < min_prec_floor:
        return False
    if baseline is None:
        return True
    # If baseline violated overshoot (>10s > 0 or p90 > 5.0) and cand fixes it cleanly, cand wins!
    if not passes_overshoot_guardrails(baseline, max_ov10=0):
        return True
    return score_metric(cand) > score_metric(baseline) + tie_margin


def fmt_row(label, summary):
    hit = "{:.2f} ({}/{})".format(summary["hit_share"] or 0.0, summary["hit_segments"], summary["true_segments"])
    out_b = summary["share_completely_before"] or 0.0
    out_a = summary["share_completely_after"] or 0.0
    return (
        f"| {label:<42} | {evaluate.format_number(summary['pooled_precision'])} | "
        f"{evaluate.format_number(summary['pooled_recall'])} | {evaluate.format_number(summary['pooled_f1'])} | "
        f"{hit:<14} | {evaluate.format_number(summary['mean_overshoot_seconds'])} / "
        f"{evaluate.format_number(summary['p90_overshoot_seconds'])} / {evaluate.format_number(summary['max_overshoot_seconds'])} | "
        f"{summary['videos_overshoot_over_10s']} | {out_b + out_a:.2f} ({out_b:.2f}/{out_a:.2f}) |"
    )


def print_table(title, rows):
    print("\n### " + title)
    print("| Variant                                    | P    | R    | F1   | Hits (IoU>=0.5)| Ov mean/p90/max   | >10s | Outside (b/a)   |")
    print("|---|---|---|---|---|---|---|---|")
    for label, summary in rows:
        print(fmt_row(label, summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    t0 = time.monotonic()

    # Load ONLY training and validation data (NEVER live_test, de_ext, or EN test split!).
    browser_de_all = train_model.load_videos(DATA_DIR / "browser_train" / "de")
    de_fit, browser_de_val = train_model.split_videos(browser_de_all, 0.2, 42)
    de_calib = train_model.load_videos(DATA_DIR / "eval" / "de_calib")
    live_calib = evaluate.load_live_videos(DATA_DIR / "eval", "calib")
    live_calib_de = [v for v in live_calib if v.get("language") == "de"]
    live_calib_en = [v for v in live_calib if v.get("language") == "en"]
    de_val_primary = browser_de_val + live_calib_de

    own_en_all = train_model.load_videos(DATA_DIR / "videos")
    en_train_own, _en_test_own = train_model.split_videos(own_en_all, train_model.TEST_FRACTION, train_model.SPLIT_SEED)
    en_fit_own, en_val_own = train_model.split_videos(en_train_own, train_model.VALIDATION_FRACTION, train_model.VALIDATION_SEED)
    en_ext = train_model.remove_duplicate_videos(train_model.load_videos(DATA_DIR / "external" / "videos_en"), own_en_all)
    en_fit = en_fit_own + en_ext
    en_val_primary = en_val_own + live_calib_en

    print(
        f"Loaded DE: fit={len(de_fit)}, val={len(de_val_primary)} ({len(browser_de_val)} browser + {len(live_calib_de)} live_calib), de_calib={len(de_calib)}"
    )
    print(
        f"Loaded EN: fit={len(en_fit)} ({len(en_fit_own)} own + {len(en_ext)} ext), val={len(en_val_primary)} ({len(en_val_own)} own + {len(live_calib_en)} live_calib)"
    )

    report = {"de": {}, "en": {}, "winners": {}}

    # Precompute texts, labels, extra matrices, and Stage-1 compact vocabs ONCE per language.
    de_texts, de_labels, de_w1, de_ex = build_training_arrays(de_fit, include_extra=True, hard_neg_weight=1.0)
    de_vocab = select_compact_vocabulary(de_texts, de_labels, de_w1, max_discriminative=50000, max_frequent=15000, C=1.0)
    de_vec, de_X = build_compact_vectorizer_and_matrix(de_texts, de_vocab)
    de_val_pre = precompute_val_features(de_vec, de_val_primary)
    de_calib_pre = precompute_val_features(de_vec, de_calib)
    live_de_pre = precompute_val_features(de_vec, live_calib_de)
    print(f"DE compact vocab={len(de_vocab)} built in {time.monotonic() - t0:.1f}s")

    en_texts, en_labels, en_w1, en_ex = build_training_arrays(en_fit, include_extra=True, hard_neg_weight=1.0)
    en_vocab = select_compact_vocabulary(en_texts, en_labels, en_w1, max_discriminative=65000, max_frequent=15000, C=1.0)
    en_vec, en_X = build_compact_vectorizer_and_matrix(en_texts, en_vocab)
    en_val_pre = precompute_val_features(en_vec, en_val_primary)
    live_en_pre = precompute_val_features(en_vec, live_calib_en)
    print(f"EN compact vocab={len(en_vocab)} built in {time.monotonic() - t0:.1f}s")

    # ==================== STEP 3.1: DE ML vs keyword-v7 & EN compact baseline ====================
    kw_de_primary = evaluate.summarize([evaluate.evaluate_video(keyword_detector.detect_segments(v["snippets"]), v["sponsor_segments"]) for v in de_val_primary])
    kw_de_calib = evaluate.summarize([evaluate.evaluate_video(keyword_detector.detect_segments(v["snippets"]), v["sponsor_segments"]) for v in de_calib])
    de_rows_31 = [("keyword-v7 (DE val 39)", kw_de_primary), ("keyword-v7 (de_calib 25)", kw_de_calib)]

    best_de_31 = None
    best_de_31_cfg = {"C": 1.0, "threshold": 0.6}
    for C in (0.5, 1.0, 2.0):
        m = fit_from_precomputed_tfidf(de_vec, de_X, de_labels, de_w1, extra_matrix=None, C=C)
        sc = score_precomputed(m, de_val_pre)
        for thr in (0.45, 0.50, 0.55, 0.60):
            s = eval_precomputed(de_val_primary, sc, decoder="anchors", threshold=thr, end_offset_seconds=2.0)
            de_rows_31.append((f"ml-de C={C} thr={thr} (anchors)", s))
            if is_better_candidate(s, best_de_31, min_prec_floor=0.60):
                best_de_31 = s
                best_de_31_cfg = {"C": C, "threshold": thr}
    print_table("Step 3.1: German ML vs keyword-v7 (DE primary val = 39 browser videos)", de_rows_31)
    print("Step 3.1 DE selected:", best_de_31_cfg)
    report["de"]["step_3_1"] = {"keyword_v7": kw_de_primary, "keyword_v7_de_calib": kw_de_calib, "best_ml_de": best_de_31, "cfg": best_de_31_cfg}

    en_m_base = fit_from_precomputed_tfidf(en_vec, en_X, en_labels, en_w1, extra_matrix=None, C=1.0)
    en_sc_base = score_precomputed(en_m_base, en_val_pre)
    en_base_s = eval_precomputed(en_val_primary, en_sc_base, decoder="anchors", threshold=0.50, end_offset_seconds=2.0)
    en_base_live = eval_precomputed(live_calib_en, score_precomputed(en_m_base, live_en_pre), decoder="anchors", threshold=0.50, end_offset_seconds=2.0)
    print_table("Step 3.1 EN baseline (compact refitted TF-IDF + anchors)", [
        ("ml-en compact base (EN val 24)", en_base_s),
        ("ml-en compact base (live_calib EN 12)", en_base_live),
    ])
    report["en"]["step_3_1_base"] = {"en_val": en_base_s, "live_calib_en": en_base_live}

    # ==================== STEP 3.2: Hard Negatives (selfpromo/interaction/outro) ====================
    de_rows_32 = []
    best_de_w = 1.0
    best_de_32 = best_de_31
    for w_neg in (1.0, 2.0, 3.0, 5.0):
        _, _, sw, _ = build_training_arrays(de_fit, include_extra=False, hard_neg_weight=w_neg)
        m = fit_from_precomputed_tfidf(de_vec, de_X, de_labels, sw, extra_matrix=None, C=best_de_31_cfg["C"])
        sc = score_precomputed(m, de_val_pre)
        s = eval_precomputed(de_val_primary, sc, decoder="anchors", threshold=best_de_31_cfg["threshold"], end_offset_seconds=2.0)
        de_rows_32.append((f"DE hard_neg_weight={w_neg}", s))
        if w_neg > 1.0 and is_better_candidate(s, best_de_32, min_prec_floor=0.60):
            best_de_32 = s
            best_de_w = w_neg
    print_table("Step 3.2 DE: Hard Negatives (selfpromo/interaction/outro)", de_rows_32)
    print("Step 3.2 DE selected hard_neg_weight:", best_de_w)

    en_rows_32 = []
    best_en_w = 1.0
    best_en_32 = en_base_s
    for w_neg in (1.0, 2.0, 3.0, 5.0):
        _, _, sw, _ = build_training_arrays(en_fit, include_extra=False, hard_neg_weight=w_neg)
        m = fit_from_precomputed_tfidf(en_vec, en_X, en_labels, sw, extra_matrix=None, C=1.0)
        sc = score_precomputed(m, en_val_pre)
        s = eval_precomputed(en_val_primary, sc, decoder="anchors", threshold=0.50, end_offset_seconds=2.0)
        en_rows_32.append((f"EN hard_neg_weight={w_neg}", s))
        if w_neg > 1.0 and is_better_candidate(s, best_en_32, min_prec_floor=0.45):
            best_en_32 = s
            best_en_w = w_neg
    print_table("Step 3.2 EN: Hard Negatives (selfpromo/interaction/outro)", en_rows_32)
    print("Step 3.2 EN selected hard_neg_weight:", best_en_w)
    report["de"]["step_3_2"] = {"rows": {k: v for k, v in de_rows_32}, "best_weight": best_de_w}
    report["en"]["step_3_2"] = {"rows": {k: v for k, v in en_rows_32}, "best_weight": best_en_w}

    # ==================== STEP 3.3: Extra Features ====================
    _, _, de_sw_best, _ = build_training_arrays(de_fit, include_extra=False, hard_neg_weight=best_de_w)
    de_m_no_ex = fit_from_precomputed_tfidf(de_vec, de_X, de_labels, de_sw_best, extra_matrix=None, C=best_de_31_cfg["C"])
    de_m_ex = fit_from_precomputed_tfidf(de_vec, de_X, de_labels, de_sw_best, extra_matrix=de_ex, C=best_de_31_cfg["C"])
    de_sc_no_ex = score_precomputed(de_m_no_ex, de_val_pre)
    de_sc_ex = score_precomputed(de_m_ex, de_val_pre)

    de_s_no_ex = eval_precomputed(de_val_primary, de_sc_no_ex, decoder="anchors", threshold=best_de_31_cfg["threshold"], end_offset_seconds=2.0)
    de_rows_33 = [("DE without extra features", de_s_no_ex)]
    best_de_ex = False
    best_de_33 = de_s_no_ex
    best_de_33_thr = best_de_31_cfg["threshold"]
    for thr in (0.50, 0.55, 0.60, 0.65, 0.70):
        s = eval_precomputed(de_val_primary, de_sc_ex, decoder="anchors", threshold=thr, end_offset_seconds=2.0)
        de_rows_33.append((f"DE +extra_features thr={thr}", s))
        if is_better_candidate(s, best_de_33, min_prec_floor=0.60):
            best_de_33 = s
            best_de_ex = True
            best_de_33_thr = thr
    print_table("Step 3.3 DE: Extra Features", de_rows_33)
    print("Step 3.3 DE extra_weights:", de_m_ex["extra_weights"], "| use_extra:", best_de_ex, "thr:", best_de_33_thr)

    _, _, en_sw_best, _ = build_training_arrays(en_fit, include_extra=False, hard_neg_weight=best_en_w)
    en_m_no_ex = fit_from_precomputed_tfidf(en_vec, en_X, en_labels, en_sw_best, extra_matrix=None, C=1.0)
    en_m_ex = fit_from_precomputed_tfidf(en_vec, en_X, en_labels, en_sw_best, extra_matrix=en_ex, C=1.0)
    en_sc_no_ex = score_precomputed(en_m_no_ex, en_val_pre)
    en_sc_ex = score_precomputed(en_m_ex, en_val_pre)

    en_s_no_ex = eval_precomputed(en_val_primary, en_sc_no_ex, decoder="anchors", threshold=0.50, end_offset_seconds=2.0)
    en_rows_33 = [("EN without extra features", en_s_no_ex)]
    best_en_ex = False
    best_en_33 = en_s_no_ex
    best_en_33_thr = 0.50
    for thr in (0.45, 0.50, 0.55, 0.60, 0.65):
        s = eval_precomputed(en_val_primary, en_sc_ex, decoder="anchors", threshold=thr, end_offset_seconds=2.0)
        en_rows_33.append((f"EN +extra_features thr={thr}", s))
        if is_better_candidate(s, best_en_33, min_prec_floor=0.45):
            best_en_33 = s
            best_en_ex = True
            best_en_33_thr = thr
    print_table("Step 3.3 EN: Extra Features", en_rows_33)
    print("Step 3.3 EN extra_weights:", en_m_ex["extra_weights"], "| use_extra:", best_en_ex, "thr:", best_en_33_thr)
    report["de"]["step_3_3"] = {"rows": {k: v for k, v in de_rows_33}, "use_extra": best_de_ex, "thr": best_de_33_thr, "extra_weights": de_m_ex["extra_weights"]}
    report["en"]["step_3_3"] = {"rows": {k: v for k, v in en_rows_33}, "use_extra": best_en_ex, "thr": best_en_33_thr, "extra_weights": en_m_ex["extra_weights"]}

    # ==================== STEP 3.4: 2-State HMM + Viterbi vs Anchor Rules ====================
    de_hmm_base = hmm_decoder.learn_hmm_parameters(de_fit)
    en_hmm_base = hmm_decoder.learn_hmm_parameters(en_fit_own)
    print("\nLearned DE HMM base params:", de_hmm_base)
    print("Learned EN HMM base params:", en_hmm_base)

    def evaluate_step_34(lang_name, videos, sc_no_ex, sc_ex, cur_use_ex, anchor_thr, hmm_base, min_prec):
        active_sc = sc_ex if cur_use_ex else sc_no_ex
        anc_s = eval_precomputed(videos, active_sc, decoder="anchors", threshold=anchor_thr, end_offset_seconds=2.0)
        plain_s = eval_precomputed(videos, active_sc, decoder="plain", threshold=anchor_thr, end_offset_seconds=2.0)
        rows = [
            (f"{lang_name} plain merging (ex={cur_use_ex}, thr={anchor_thr})", plain_s),
            (f"{lang_name} anchor rules (ex={cur_use_ex}, thr={anchor_thr})", anc_s),
        ]

        best_hmm = None
        best_hmm_cfg = None
        # Test HMM both on current active model AND on +extra_features (since HMM suppresses tail spikes!).
        feature_variants = [(cur_use_ex, active_sc)]
        if not cur_use_ex:
            feature_variants.append((True, sc_ex))

        for use_ex_flag, sc in feature_variants:
            default_s = eval_precomputed(videos, sc, decoder="hmm", hmm_params=hmm_base, end_offset_seconds=2.0, right_trim_threshold=0.30)
            rows.append((f"{lang_name} HMM default (ex={use_ex_flag}, s=1, off=0, e=2)", default_s))
            best_for_flag = None
            best_for_flag_cfg = None
            for scale in (0.5, 0.75, 1.0, 1.25, 1.5):
                for offset in (-0.4, -0.2, 0.0, 0.2, 0.4, 0.8, 1.2):
                    for end_off in (1.0, 2.0, 3.0):
                        for rt in (0.30, 0.45):
                            params = dict(hmm_base)
                            params["emission_scale"] = scale
                            params["prior_offset"] = offset
                            s = eval_precomputed(
                                videos,
                                sc,
                                decoder="hmm",
                                hmm_params=params,
                                end_offset_seconds=end_off,
                                right_trim_threshold=rt,
                            )
                            if is_better_candidate(s, best_for_flag, min_prec_floor=min_prec, tie_margin=0.001):
                                best_for_flag = s
                                best_for_flag_cfg = {
                                    "use_extra_features": use_ex_flag,
                                    "decoder": "hmm",
                                    "hmm_params": params,
                                    "end_offset_seconds": end_off,
                                    "right_trim_threshold": rt,
                                }
            if best_for_flag is not None:
                hp = best_for_flag_cfg["hmm_params"]
                rows.append((
                    f"{lang_name} HMM best (ex={use_ex_flag}, s={hp['emission_scale']}, off={hp['prior_offset']}, e={best_for_flag_cfg['end_offset_seconds']}, rt={best_for_flag_cfg['right_trim_threshold']})",
                    best_for_flag,
                ))
                if is_better_candidate(best_for_flag, best_hmm, min_prec_floor=min_prec, tie_margin=0.001):
                    best_hmm = best_for_flag
                    best_hmm_cfg = best_for_flag_cfg

        # Pick overall winner between anchors, plain, and HMM (on tie within 0.005, simpler wins; HMM replaces rule collection on tie/win).
        winner_s = anc_s
        winner_cfg = {
            "use_extra_features": cur_use_ex,
            "decoder": "anchors",
            "threshold": anchor_thr,
            "end_offset_seconds": 2.0,
            "right_trim_threshold": 0.30,
        }
        if is_better_candidate(plain_s, winner_s, min_prec_floor=min_prec, tie_margin=-0.005):
            winner_s = plain_s
            winner_cfg = {
                "use_extra_features": cur_use_ex,
                "decoder": "plain",
                "threshold": anchor_thr,
                "end_offset_seconds": 2.0,
                "right_trim_threshold": 0.30,
            }
        if best_hmm is not None:
            if not passes_overshoot_guardrails(winner_s, max_ov10=0) or score_metric(best_hmm) >= score_metric(winner_s) - 0.005:
                winner_s = best_hmm
                winner_cfg = best_hmm_cfg
        return rows, winner_s, winner_cfg

    de_rows_34, de_s_34, de_cfg_34 = evaluate_step_34("DE", de_val_primary, de_sc_no_ex, de_sc_ex, best_de_ex, best_de_33_thr, de_hmm_base, min_prec=0.60)
    print_table("Step 3.4 DE: HMM Viterbi vs Anchor Rules", de_rows_34)
    print("Step 3.4 DE winner:", de_cfg_34)

    en_rows_34, en_s_34, en_cfg_34 = evaluate_step_34("EN", en_val_primary, en_sc_no_ex, en_sc_ex, best_en_ex, best_en_33_thr, en_hmm_base, min_prec=0.50)
    print_table("Step 3.4 EN: HMM Viterbi vs Anchor Rules", en_rows_34)
    print("Step 3.4 EN winner:", en_cfg_34)
    report["de"]["step_3_4"] = {"rows": {k: v for k, v in de_rows_34}, "cfg": de_cfg_34}
    report["en"]["step_3_4"] = {"rows": {k: v for k, v in en_rows_34}, "cfg": en_cfg_34}

    # ==================== STEP 3.5: Direct YouTube Chapter Boundaries ====================
    de_active_sc = de_sc_ex if de_cfg_34["use_extra_features"] else de_sc_no_ex
    en_active_sc = en_sc_ex if en_cfg_34["use_extra_features"] else en_sc_no_ex
    de_decode_34 = {k: v for k, v in de_cfg_34.items() if k != "use_extra_features"}
    en_decode_34 = {k: v for k, v in en_cfg_34.items() if k != "use_extra_features"}

    def eval_chapters_step(lang_name, videos, scored, decode_cfg, min_prec):
        base_s = eval_precomputed(videos, scored, use_chapters=False, **decode_cfg)
        rows = [(f"{lang_name} without direct chapters", base_s)]
        best_s = base_s
        best_off = 1.0
        for ch_off in (0.0, 1.0, 1.5):
            s = eval_precomputed(videos, scored, use_chapters=True, chapter_end_offset=ch_off, **decode_cfg)
            rows.append((f"{lang_name} +direct chapters (off={ch_off}s)", s))
            if passes_overshoot_guardrails(s, max_ov10=0) and score_metric(s) >= score_metric(best_s):
                best_s = s
                best_off = ch_off
        return rows, best_off, best_s

    de_rows_35, de_ch_off, de_final_s = eval_chapters_step("DE", de_val_primary, de_active_sc, de_decode_34, min_prec=0.60)
    print_table("Step 3.5 DE: Direct YouTube Chapter Boundaries", de_rows_35)
    en_rows_35, en_ch_off, en_final_s = eval_chapters_step("EN", en_val_primary, en_active_sc, en_decode_34, min_prec=0.50)
    print_table("Step 3.5 EN: Direct YouTube Chapter Boundaries", en_rows_35)

    # Final validation subset breakdown
    de_win_m = de_m_ex if de_cfg_34["use_extra_features"] else de_m_no_ex
    en_win_m = en_m_ex if en_cfg_34["use_extra_features"] else en_m_no_ex
    de_calib_final = eval_precomputed(de_calib, score_precomputed(de_win_m, de_calib_pre), use_chapters=True, chapter_end_offset=de_ch_off, **de_decode_34)
    live_de_final = eval_precomputed(live_calib_de, score_precomputed(de_win_m, live_de_pre), use_chapters=True, chapter_end_offset=de_ch_off, **de_decode_34)
    live_en_final = eval_precomputed(live_calib_en, score_precomputed(en_win_m, live_en_pre), use_chapters=True, chapter_end_offset=en_ch_off, **en_decode_34)

    print_table("Final Validation Check (sub-sets)", [
        ("DE final on DE primary val (39)", de_final_s),
        ("DE final on live_calib DE (12)", live_de_final),
        ("DE final on de_calib (25)", de_calib_final),
        ("EN final on EN primary val (24)", en_final_s),
        ("EN final on live_calib EN (12)", live_en_final),
    ])

    report["de"]["step_3_5"] = {"rows": {k: v for k, v in de_rows_35}, "chapter_end_offset": de_ch_off, "de_calib_final": de_calib_final, "live_calib_de_final": live_de_final}
    report["en"]["step_3_5"] = {"rows": {k: v for k, v in en_rows_35}, "chapter_end_offset": en_ch_off, "live_calib_en_final": live_en_final}
    report["winners"] = {
        "de": {
            "C": best_de_31_cfg["C"],
            "hard_neg_weight": best_de_w,
            "use_chapters": True,
            "chapter_end_offset": de_ch_off,
            **de_cfg_34,
        },
        "en": {
            "C": 1.0,
            "hard_neg_weight": best_en_w,
            "use_chapters": True,
            "chapter_end_offset": en_ch_off,
            **en_cfg_34,
        },
    }
    print(f"\nCompleted Step 3 ablation in {time.monotonic() - t0:.1f}s")
    print("WINNERS:", json.dumps(report["winners"], indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
