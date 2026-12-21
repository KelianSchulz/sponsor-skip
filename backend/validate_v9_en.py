"""ml-v9 English ablation on VALIDATION data only (never live_test, live_test_en2, EN test split).

Usage (from backend/):
    python validate_v9_en.py [--cache-dir /tmp/v9cache] [--out-json path]

Compares all requested hypotheses strictly on validation sets:
  1. Feature modes:
     - v8       : 8 extra features with original 150 s prox_after_intro
     - gated    : 8 extra features with prox_after_intro ending after CTA cluster or transition
     - off      : 7 extra features (prox_after_intro omitted/zeroed)
     - no_extra : compact refitted TF-IDF only (no extra features, like ml-de-v8 / ml-v7)
  2. Training mixture & HMM trained on English browser data (browser_train/en fit split):
     - all         : own_fit + external + browser_fit (sample weight 1.0)
     - browser_4x  : own_fit + external + browser_fit (browser_fit weighted 4x)
     - browser_own : own_fit + browser_fit only (no ScriptSmith half-lines)
     - Decoders: anchor rules (thresholds + right_trim_max_steps) vs 2-state HMM Viterbi
       whose transition matrix is learned on English browser-format data (browser_fit).
  3. Structural safeguard against jumping too far:
     - End <= last CTA end + K s (and tighter early K for segments starting < 30 s)
     - Optional transition-phrase cut ("off", "early", "all")
     - Optional early-sponsor (< 30 s) speech-pause / [Music] cut (None, 4.5 s)
  4. v7 reference (retrained in memory on own_fit + external, plus shipped ml-v7 on browser val).

Selection rule:
  - Must achieve p90 overshoot <= 5.0 s AND 0 videos > 10 s AND pooled P >= 0.55 on BOTH
    pooled validation (EN_val + live_calib EN + browser_en_val) AND browser_pooled validation
    (live_calib EN + browser_en_val).
  - Rank passing candidates by most IoU >= 0.5 hits on pooled validation, tie-breaking by
    browser_pooled hits, pooled F1, then lower p90 overshoot.
  - If NO repaired v8/v9 variant passes, English falls back to v7.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import joblib
import numpy

import anchor_boundaries
import chapter_detector
import compare_v7_v8_test
import evaluate
import extra_features
import hmm_decoder
import keyword_detector
import ml_detector
import segment_merging
import train_model
import validate_step3

DATA_DIR = Path(__file__).parent / "data"
FEATURE_MODES = ("v8", "gated", "off", "no_extra")
CAP_VALUES = (None, 2.0, 3.0, 4.0, 5.0, 8.0, 11.0)
CAP_EARLY_VALUES = ("same", 0.0, 2.0, 3.0)
TRANSITION_CUTS = ("off", "early", "all")
EARLY_PAUSE_CUTS = (None, 4.5)
ANCHOR_THRESHOLDS = (0.45, 0.50, 0.55, 0.60)
RIGHT_TRIM_STEPS = (2, 6)
HMM_SCALES = (0.75, 1.0, 1.25)
HMM_OFFSETS = (-0.4, 0.0, 0.4, 0.8)
HMM_END_OFFSETS = (1.0, 2.0, 3.0)
MIN_PRECISION_FLOOR = 0.55


def load_sets():
    own_all = train_model.load_videos(DATA_DIR / "videos")
    own_train, _own_test = train_model.split_videos(own_all, train_model.TEST_FRACTION, train_model.SPLIT_SEED)
    own_fit, en_val = train_model.split_videos(own_train, train_model.VALIDATION_FRACTION, train_model.VALIDATION_SEED)
    external = train_model.remove_duplicate_videos(train_model.load_videos(DATA_DIR / "external" / "videos_en"), own_all)

    live_calib_en = []
    for video in evaluate.load_live_videos(DATA_DIR / "eval", "calib"):
        if video.get("language") == "en":
            live_calib_en.append(video)

    browser_fit = []
    browser_val = []
    browser_dir = DATA_DIR / "browser_train" / "en"
    if browser_dir.is_dir():
        browser_all = train_model.load_videos(browser_dir)
        if len(browser_all) >= 5:
            browser_fit, browser_val = train_model.split_videos(browser_all, 0.35, 42)

    val_sets = {"EN_val": en_val, "live_calib_en": live_calib_en}
    if len(browser_val) > 0:
        val_sets["browser_en_val"] = browser_val
    return {
        "own_fit": own_fit,
        "external": external,
        "browser_fit": browser_fit,
        "val_sets": val_sets,
    }


def build_mixture_arrays(videos_with_weights, feature_mode):
    """Build (texts, labels, sample_weights, extra_matrix_or_None) with per-video weights."""
    texts = []
    labels = []
    weights = []
    extra_rows = []
    include_extra = feature_mode != "no_extra"

    for video, video_weight in videos_with_weights:
        snippets = video["snippets"]
        if len(snippets) == 0:
            continue
        sponsor_segments = video.get("sponsor_segments") or []
        video_texts = ml_detector.build_snippet_texts(snippets)
        video_extra = None
        if include_extra:
            hits = keyword_detector.find_anchor_hits(snippets)
            transitions = keyword_detector.find_transition_indices(snippets) if feature_mode == "gated" else None
            video_extra = extra_features.compute_extra_features(
                snippets,
                hits,
                chapters=video.get("chapters"),
                video_duration=video.get("video_duration"),
                prox_mode=feature_mode,
                transition_indices=transitions,
            )

        for index in range(len(snippets)):
            snippet = snippets[index]
            texts.append(video_texts[index])
            if "is_sponsor" in snippet:
                is_sp = bool(snippet["is_sponsor"])
            else:
                is_sp = validate_step3.is_in_segments(validate_step3.snippet_midpoint_raw(snippet), sponsor_segments)
            labels.append(1 if is_sp else 0)
            weights.append(float(video_weight))
            if include_extra:
                extra_rows.append(video_extra[index])

    extra_matrix = numpy.asarray(extra_rows, dtype=numpy.float64) if include_extra else None
    return texts, labels, numpy.asarray(weights, dtype=numpy.float64), extra_matrix


def precompute_val(vec, videos, feature_mode):
    items = []
    lookahead = min(ml_detector.RIGHT_LOOKAHEAD_SNIPPETS, ml_detector.CONTEXT_SNIPPETS)
    include_extra = feature_mode != "no_extra"
    for video in videos:
        snippets = video["snippets"]
        texts = ml_detector.build_snippet_texts(snippets)
        right_texts = []
        for index in range(len(snippets)):
            right_texts.append(ml_detector.build_causal_right_text(snippets, index, lookahead))
        hits = keyword_detector.find_anchor_hits(snippets)
        transitions = keyword_detector.find_transition_indices(snippets)
        ex = None
        ex_causal = None
        if include_extra:
            context = {"chapters": video.get("chapters"), "video_duration": video.get("video_duration")}
            ex = numpy.asarray(
                extra_features.compute_extra_features(
                    snippets, hits, prox_mode=feature_mode, transition_indices=transitions, **context
                ),
                dtype=numpy.float64,
            )
            ex_causal = numpy.asarray(
                extra_features.compute_extra_features(snippets, hits, causal=True, **context), dtype=numpy.float64
            )
        items.append(
            {
                "X": vec.transform(texts),
                "X_right": vec.transform(right_texts),
                "hits": hits,
                "transitions": transitions,
                "ex": ex,
                "ex_causal": ex_causal,
            }
        )
    return items


def score(model, items):
    w_extra = None
    if model["use_extra_features"]:
        w_extra = numpy.asarray([model["extra_weights"][name] for name in extra_features.EXTRA_FEATURE_NAMES])
    scored = []
    for item in items:
        logits = item["X"].dot(model["tfidf_coef"]) + model["intercept"]
        right = item["X_right"].dot(model["tfidf_coef"]) + model["intercept"]
        if w_extra is not None:
            logits = logits + item["ex"].dot(w_extra)
            right = right + item["ex_causal"].dot(w_extra)
        probs = [1.0 / (1.0 + math.exp(-float(v))) for v in logits]
        right_probs = [1.0 / (1.0 + math.exp(-float(v))) for v in right]
        scored.append((probs, right_probs, item["hits"], item["transitions"]))
    return scored


def decode_base(video, scored_item, decoder_cfg):
    """Run decoder (anchors or HMM) once per (model, decoder_cfg), before applying structural guards."""
    probs, right_probs, hits, transitions = scored_item
    snippets = video["snippets"]
    if len(snippets) == 0:
        return [], hits, transitions, []

    end_offset = float(decoder_cfg.get("end_offset_seconds", 2.0))
    right_trim_steps = int(decoder_cfg.get("right_trim_max_steps", ml_detector.RIGHT_TRIM_MAX_STEPS))

    def right_fn(index):
        return right_probs[index]

    if decoder_cfg["decoder"] == "hmm":
        segments = hmm_decoder.viterbi_decode_segments(
            snippets,
            probs,
            decoder_cfg["hmm_params"],
            end_offset_seconds=end_offset,
            max_snippet_duration=segment_merging.MAX_SNIPPET_DURATION_SECONDS,
            right_edge_score_fn=right_fn,
            right_trim_threshold=0.30,
            right_trim_max_steps=right_trim_steps,
        )
    else:
        prob_pairs = [[1.0 - p, p] for p in probs]
        segments = segment_merging.segments_from_probabilities(
            snippets,
            prob_pairs,
            float(decoder_cfg.get("threshold", 0.5)),
            ml_detector.MAX_GAP_SECONDS,
            ml_detector.MIN_SEGMENT_SECONDS,
            end_offset,
            max_snippet_duration=segment_merging.MAX_SNIPPET_DURATION_SECONDS,
            right_edge_score_fn=right_fn,
            right_trim_threshold=0.30,
            right_trim_max_steps=right_trim_steps,
        )
        if decoder_cfg["decoder"] == "anchors":
            segments = anchor_boundaries.adjust_segments_with_anchors(snippets, segments, hits)

    chapter_segments = chapter_detector.sponsor_segments_from_chapters(
        video.get("chapters"), snippets=snippets, end_offset_seconds=1.0
    )
    return segments, hits, transitions, chapter_segments


def apply_guard_and_chapters(video, base_decoded, guard_cfg):
    segments, hits, transitions, chapter_segments = base_decoded
    snippets = video["snippets"]
    if len(snippets) == 0:
        return []
    cap = guard_cfg["cap"]
    cap_early = guard_cfg["cap_early"]
    if cap_early == "same":
        cap_early = None
    early_pause = guard_cfg["early_pause"]
    if cap is not None or guard_cfg["transition_cut"] != "off" or early_pause is not None:
        segments = anchor_boundaries.cap_segments_after_cta(
            snippets,
            segments,
            hits,
            cap,
            max_after_cta_early_seconds=cap_early if cap is not None else None,
            transition_indices=transitions,
            transition_cut=guard_cfg["transition_cut"],
            early_pause_cut_seconds=early_pause,
        )
    return chapter_detector.merge_chapter_and_detected_segments(chapter_segments, segments)


def predecode_sets(val_sets, scored_sets, decoder_cfg):
    decoded = {}
    for name, videos in val_sets.items():
        if len(videos) == 0:
            continue
        decoded[name] = [decode_base(video, item, decoder_cfg) for video, item in zip(videos, scored_sets[name])]
    return decoded


def summarize_sets_predecoded(val_sets, decoded_sets, guard_cfg):
    per_set = {}
    pooled_results = []
    browser_results = []
    for name, videos in val_sets.items():
        if len(videos) == 0:
            continue
        results = []
        for video, base_dec in zip(videos, decoded_sets[name]):
            results.append(evaluate.evaluate_video(apply_guard_and_chapters(video, base_dec, guard_cfg), video["sponsor_segments"]))
        per_set[name] = evaluate.summarize(results)
        pooled_results.extend(results)
        if name != "EN_val":
            browser_results.extend(results)
    per_set["browser_pooled"] = evaluate.summarize(browser_results)
    per_set["pooled"] = evaluate.summarize(pooled_results)
    return per_set


def passes_one(summary):
    p90 = summary["p90_overshoot_seconds"]
    prec = summary["pooled_precision"] or 0.0
    return (p90 is None or p90 <= 5.0) and summary["videos_overshoot_over_10s"] == 0 and prec >= MIN_PRECISION_FLOOR


def passes_all(per_set):
    return passes_one(per_set["pooled"]) and passes_one(per_set["browser_pooled"])


def rank_key(per_set):
    pooled = per_set["pooled"]
    browser = per_set["browser_pooled"]
    p90 = pooled["p90_overshoot_seconds"] if pooled["p90_overshoot_seconds"] is not None else 99.0
    return (
        pooled["hit_segments"],
        browser["hit_segments"],
        pooled["pooled_f1"] or 0.0,
        -p90,
    )


def v7_reference(sets, val_sets):
    """Evaluate v7 (retrained in memory on own_fit + external, plus shipped ml-v7 on browser val)."""
    fit_videos = sets["own_fit"] + sets["external"]
    texts, labels = train_model.build_texts_and_labels(fit_videos)
    pipeline = train_model.train_pipeline(texts, labels)
    per_set = {}
    pooled = []
    browser = []
    shipped_browser = []
    with tempfile.TemporaryDirectory() as tmp:
        v7_detect, _kw, v7_ml = compare_v7_v8_test.load_v7_store_detector(Path(tmp))
        shipped_model = v7_ml._loaded_model

        for name in ("live_calib_en", "browser_en_val"):
            for video in val_sets.get(name, []):
                shipped_browser.append(evaluate.evaluate_video(v7_detect(video, "en"), video["sponsor_segments"]))

        v7_ml._loaded_model = pipeline
        for name, videos in val_sets.items():
            results = []
            for video in videos:
                results.append(evaluate.evaluate_video(v7_detect(video, "en"), video["sponsor_segments"]))
            per_set[name] = evaluate.summarize(results)
            pooled.extend(results)
            if name != "EN_val":
                browser.extend(results)
        v7_ml._loaded_model = shipped_model
    per_set["browser_pooled"] = evaluate.summarize(browser)
    per_set["pooled"] = evaluate.summarize(pooled)
    per_set["shipped_v7_browser_pooled"] = evaluate.summarize(shipped_browser)
    return per_set


def cache_key(tag, videos):
    digest = hashlib.md5(tag.encode("utf-8"))
    for video in videos:
        digest.update(video["video_id"].encode("utf-8"))
    return digest.hexdigest()[:12]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/sponsor_skip_v9_cache"))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--skip-v7", action="store_true")
    args = parser.parse_args()
    t0 = time.monotonic()

    sets = load_sets()
    val_sets = sets["val_sets"]
    print(
        f"Loaded fit: {len(sets['own_fit'])} own + {len(sets['external'])} external + {len(sets['browser_fit'])} browser EN | "
        + ", ".join(f"{k}={len(v)}" for k, v in val_sets.items())
    )

    hmm_source = sets["browser_fit"] if len(sets["browser_fit"]) >= 10 else sets["own_fit"]
    hmm_base = hmm_decoder.learn_hmm_parameters(hmm_source)
    print(f"HMM base learned on {len(hmm_source)} {'browser_fit' if len(sets['browser_fit']) >= 10 else 'own_fit'} videos: {hmm_base}")

    decoder_cfgs = []
    for threshold in ANCHOR_THRESHOLDS:
        for rt_steps in RIGHT_TRIM_STEPS:
            decoder_cfgs.append(
                {
                    "label": f"anchors thr={threshold} rt={rt_steps}",
                    "decoder": "anchors",
                    "threshold": threshold,
                    "end_offset_seconds": 2.0,
                    "right_trim_max_steps": rt_steps,
                }
            )
    for scale in HMM_SCALES:
        for offset in HMM_OFFSETS:
            for end_off in HMM_END_OFFSETS:
                params = dict(hmm_base)
                params["emission_scale"] = scale
                params["prior_offset"] = offset
                decoder_cfgs.append(
                    {
                        "label": f"hmm s={scale} off={offset} e={end_off}",
                        "decoder": "hmm",
                        "hmm_params": params,
                        "end_offset_seconds": end_off,
                        "right_trim_max_steps": 2,
                    }
                )

    guard_cfgs = []
    for cap in CAP_VALUES:
        early_values = CAP_EARLY_VALUES if cap is not None else ("same",)
        for cap_early in early_values:
            for transition_cut in TRANSITION_CUTS:
                for early_pause in EARLY_PAUSE_CUTS:
                    if early_pause is not None and cap is not None and cap > 5.0:
                        continue
                    guard_cfgs.append(
                        {
                            "cap": cap,
                            "cap_early": cap_early,
                            "transition_cut": transition_cut,
                            "early_pause": early_pause,
                        }
                    )
    print(f"Grid size per model: {len(decoder_cfgs)} decoders x {len(guard_cfgs)} guards = {len(decoder_cfgs) * len(guard_cfgs)}")

    mixtures = {
        "all": [(v, 1.0) for v in sets["own_fit"]] + [(v, 1.0) for v in sets["external"]] + [(v, 1.0) for v in sets["browser_fit"]],
        "browser_4x": [(v, 1.0) for v in sets["own_fit"]] + [(v, 1.0) for v in sets["external"]] + [(v, 4.0) for v in sets["browser_fit"]],
        "browser_own": [(v, 1.0) for v in sets["own_fit"]] + [(v, 2.0) for v in sets["browser_fit"]],
    }
    active_mixtures = ["all"]
    if len(sets["browser_fit"]) >= 10:
        active_mixtures = ["all", "browser_4x", "browser_own"]

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "hmm_source": "browser_fit" if len(sets["browser_fit"]) >= 10 else "own_fit",
        "hmm_source_count": len(hmm_source),
        "hmm_base": hmm_base,
        "val_counts": {k: len(v) for k, v in val_sets.items()},
        "best_by_family": {},
        "winner": None,
    }

    best_by_family = {}
    winner = None
    no_guard = {"cap": None, "cap_early": "same", "transition_cut": "off", "early_pause": None}
    v8_baseline_summary = None

    for mix_name in active_mixtures:
        mix_videos_w = mixtures[mix_name]
        mix_videos = [v for v, _w in mix_videos_w]
        cache_file = args.cache_dir / f"mix_{mix_name}_{cache_key(mix_name, mix_videos)}.joblib"
        if cache_file.exists():
            labels, sample_weights, vec, X = joblib.load(cache_file)
        else:
            texts, labels, sample_weights, _ = build_mixture_arrays(mix_videos_w, "no_extra")
            max_disc = 50000 if mix_name == "browser_own" else 65000
            vocab = validate_step3.select_compact_vocabulary(texts, labels, sample_weights, max_disc, 15000, C=1.0)
            vec, X = validate_step3.build_compact_vectorizer_and_matrix(texts, vocab)
            joblib.dump((labels, sample_weights, vec, X), cache_file)
        print(f"\n=== Mixture '{mix_name}': {len(mix_videos)} videos, X={X.shape} ({time.monotonic() - t0:.0f}s) ===", flush=True)

        for feature_mode in FEATURE_MODES:
            if mix_name != "all" and feature_mode == "v8":
                continue
            if feature_mode == "no_extra":
                ex_mat = None
            else:
                _, _, _, ex_mat = build_mixture_arrays(mix_videos_w, feature_mode)

            model = validate_step3.fit_from_precomputed_tfidf(vec, X, labels, sample_weights, extra_matrix=ex_mat, C=1.0)
            print(f"  feature_mode={feature_mode}: extra_weights={model['extra_weights']} ({time.monotonic() - t0:.0f}s)", flush=True)
            scored_sets = {}
            for name, videos in val_sets.items():
                scored_sets[name] = score(model, precompute_val(vec, videos, feature_mode))

            for decoder_cfg in decoder_cfgs:
                decoded_sets = predecode_sets(val_sets, scored_sets, decoder_cfg)
                for guard_cfg in guard_cfgs:
                    per_set = summarize_sets_predecoded(val_sets, decoded_sets, guard_cfg)
                    if (
                        mix_name == "all"
                        and feature_mode == "v8"
                        and decoder_cfg["label"] == "anchors thr=0.5 rt=2"
                        and guard_cfg == no_guard
                    ):
                        v8_baseline_summary = per_set

                    is_unguarded = guard_cfg == no_guard
                    family = f"{mix_name}/{feature_mode}/{decoder_cfg['decoder']}/{'no_guard' if is_unguarded else 'guard'}"
                    cand = {
                        "mixture": mix_name,
                        "feature_mode": feature_mode,
                        "decoder": {k: v for k, v in decoder_cfg.items() if k != "hmm_params"},
                        "hmm_params": decoder_cfg.get("hmm_params"),
                        "guard": guard_cfg,
                        "extra_weights": model["extra_weights"],
                        "per_set": per_set,
                        "passes": passes_all(per_set),
                    }
                    cur = best_by_family.get(family)
                    if cur is None:
                        best_by_family[family] = cand
                    elif (cand["passes"] and not cur["passes"]) or (
                        cand["passes"] == cur["passes"] and rank_key(per_set) > rank_key(cur["per_set"])
                    ):
                        best_by_family[family] = cand

                    if cand["passes"]:
                        if winner is None or rank_key(per_set) > rank_key(winner["per_set"]):
                            winner = cand

    if not args.skip_v7:
        report["v7"] = v7_reference(sets, val_sets)
        print(f"\nv7 reference done ({time.monotonic() - t0:.0f}s)")

    report["v8_baseline"] = v8_baseline_summary
    report["best_by_family"] = best_by_family
    report["winner"] = winner

    rows = []
    if "v7" in report:
        rows.append(("v7 reference (retrained, pooled)", report["v7"]["pooled"]))
        rows.append(("v7 shipped (browser_pooled)", report["v7"]["shipped_v7_browser_pooled"]))
    if v8_baseline_summary is not None:
        rows.append(("v8 as shipped (all/v8/anchors 0.5)", v8_baseline_summary["pooled"]))
    for family in sorted(best_by_family):
        cand = best_by_family[family]
        tag = "PASS" if cand["passes"] else "FAIL"
        rows.append((f"[{tag}] {family}", cand["per_set"]["pooled"]))
    validate_step3.print_table("Pooled EN Validation (EN_val + live_calib EN + browser_en_val)", rows)

    browser_rows = []
    if "v7" in report:
        browser_rows.append(("v7 shipped (browser_pooled)", report["v7"]["shipped_v7_browser_pooled"]))
    if v8_baseline_summary is not None:
        browser_rows.append(("v8 as shipped (browser_pooled)", v8_baseline_summary["browser_pooled"]))
    for family in sorted(best_by_family):
        cand = best_by_family[family]
        tag = "PASS" if cand["passes"] else "FAIL"
        browser_rows.append((f"[{tag}] {family}", cand["per_set"]["browser_pooled"]))
    validate_step3.print_table("Browser-only EN Validation (live_calib EN + browser_en_val)", browser_rows)

    if winner is None:
        print("\nNO v8/v9 variant passed p90 <= 5.0 s and 0 videos > 10 s -> English falls back to v7.")
    else:
        print(
            "\nWINNER:",
            winner["mixture"],
            winner["feature_mode"],
            winner["decoder"]["label"],
            "guard=",
            winner["guard"],
        )
        win_rows = [(name, summary) for name, summary in winner["per_set"].items()]
        validate_step3.print_table("Winner breakdown across validation sets", win_rows)

    print(f"\nDone in {time.monotonic() - t0:.0f}s")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
