"""One-time final evaluation of Store v9 (EN ml-v9, DE ml-de-v8) vs v8 and v7.

Evaluates ONCE on:
  1. Independent test sets:
     - live_test_en2 (30 new independent EN videos from 30 unseen channels, 8 early < 30 s)
     - live_test DE  (24 independent DE videos; verifies ml-de-v8 is unchanged)
     - Independent Store total (54 videos: live_test_en2 + live_test DE)
  2. Control only (NOT independent for EN):
     - old live_test EN (24 EN videos) & old live_test total (48 videos)

Also verifies 100% exact Python <-> JS end-to-end Store parity across all 104
browser-format videos (live_test_en2 + live_test + live_calib + live_reference).

Usage (from backend/):
    python evaluate_v9_final.py [--out-json path]
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import joblib

import compare_v7_v8_test
import evaluate
import keyword_detector
import ml_detector
import store_detector

V8_COMMIT = "572f752"
BACKEND_DIR = Path(__file__).parent
ROOT_DIR = BACKEND_DIR.parent
DATA_DIR = BACKEND_DIR / "data"


def load_v8_store_detector(temp_dir):
    """Load shipped ml-v8.joblib from git commit 572f752; DE uses untouched ml-de-v8."""
    model_bytes = subprocess.run(
        ["git", "show", f"{V8_COMMIT}:backend/models/ml-v8.joblib"],
        cwd=BACKEND_DIR,
        check=True,
        capture_output=True,
    ).stdout
    v8_model_path = temp_dir / "ml-v8.joblib"
    v8_model_path.write_bytes(model_bytes)
    v8_en_model = joblib.load(v8_model_path)

    def v8_store_detect(video, default_lang="en"):
        lang = video.get("language") or default_lang
        chapters = video.get("chapters")
        duration = video.get("video_duration")
        if lang == "en":
            return ml_detector.detect_segments_with_model(
                video["snippets"], v8_en_model, chapters=chapters, video_duration=duration
            )
        if lang == "de":
            return ml_detector.detect_de_segments(video["snippets"], chapters=chapters, video_duration=duration)
        return keyword_detector.detect_segments(video["snippets"], chapters=chapters, video_duration=duration)

    return v8_store_detect


def v9_store_detect(video, default_lang="en"):
    lang = video.get("language") or default_lang
    return store_detector.detect_segments(
        video["snippets"],
        lang,
        chapters=video.get("chapters"),
        video_duration=video.get("video_duration"),
    )


def verify_js_parity(videos):
    """Assert 100% exact segment parity between Python store_detector and JS extension/detector.js."""
    cases = []
    expected = []
    for video in videos:
        lang = video.get("language") or "en"
        chapters = video.get("chapters") or []
        duration = video.get("video_duration")
        py_segs = store_detector.detect_segments(video["snippets"], lang, chapters=chapters, video_duration=duration)
        expected.append(py_segs)
        cases.append(
            {
                "video_id": video["video_id"],
                "language": lang,
                "video_duration": duration,
                "chapters": chapters,
                "snippets": video["snippets"],
            }
        )

    js_script = (
        "const fs = require('fs');"
        "const d = require('./extension/detector.js');"
        "const en = JSON.parse(fs.readFileSync('./extension/models/ml-v9.json', 'utf8'));"
        "const de = JSON.parse(fs.readFileSync('./extension/models/ml-de-v8.json', 'utf8'));"
        "const cases = JSON.parse(fs.readFileSync(0, 'utf8'));"
        "const out = cases.map(c => d.detectSegmentsLocal(c.snippets, c.language, {en, de}, {chapters: c.chapters, videoDuration: c.video_duration}).segments);"
        "process.stdout.write(JSON.stringify(out));"
    )
    raw = subprocess.run(
        ["node", "-e", js_script],
        cwd=ROOT_DIR,
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    js_results = json.loads(raw)
    mismatches = []
    for video, py_segs, js_segs in zip(videos, expected, js_results):
        if py_segs != js_segs:
            mismatches.append((video["video_id"], video.get("language"), py_segs, js_segs))
    return len(videos), mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    live_test_en2 = evaluate.load_videos(DATA_DIR / "eval" / "live_test_en2")
    live_test_en2_early = [v for v in live_test_en2 if any(s["start"] < 30.0 for s in v["sponsor_segments"])]
    live_test = evaluate.load_live_videos(DATA_DIR / "eval", "test")
    live_test_en = [v for v in live_test if v.get("language") == "en"]
    live_test_de = [v for v in live_test if v.get("language") == "de"]
    live_calib = evaluate.load_live_videos(DATA_DIR / "eval", "calib")
    live_ref = evaluate.load_videos(DATA_DIR / "live_reference")
    independent_all = live_test_en2 + live_test_de

    print(
        f"Loaded live_test_en2={len(live_test_en2)} ({len(live_test_en2_early)} early <30s), "
        f"live_test DE={len(live_test_de)}, old live_test EN={len(live_test_en)}"
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        v7_detect, _, _ = compare_v7_v8_test.load_v7_store_detector(tmp_path)
        v8_detect = load_v8_store_detector(tmp_path)

        # Primary independent sets
        en2_v7, _ = compare_v7_v8_test.eval_set(live_test_en2, v7_detect, "en")
        en2_v8, pv_en2_v8 = compare_v7_v8_test.eval_set(live_test_en2, v8_detect, "en")
        en2_v9, pv_en2_v9 = compare_v7_v8_test.eval_set(live_test_en2, v9_store_detect, "en")

        en2_early_v7, _ = compare_v7_v8_test.eval_set(live_test_en2_early, v7_detect, "en")
        en2_early_v8, _ = compare_v7_v8_test.eval_set(live_test_en2_early, v8_detect, "en")
        en2_early_v9, _ = compare_v7_v8_test.eval_set(live_test_en2_early, v9_store_detect, "en")

        de_v7, _ = compare_v7_v8_test.eval_set(live_test_de, v7_detect, "de")
        de_v8, _ = compare_v7_v8_test.eval_set(live_test_de, v8_detect, "de")
        de_v9, pv_de_v9 = compare_v7_v8_test.eval_set(live_test_de, v9_store_detect, "de")

        ind_v7, _ = compare_v7_v8_test.eval_set(independent_all, v7_detect, "en")
        ind_v8, _ = compare_v7_v8_test.eval_set(independent_all, v8_detect, "en")
        ind_v9, _ = compare_v7_v8_test.eval_set(independent_all, v9_store_detect, "en")

        # Control only: old live_test (not independent for EN)
        old_en_v7, _ = compare_v7_v8_test.eval_set(live_test_en, v7_detect, "en")
        old_en_v8, _ = compare_v7_v8_test.eval_set(live_test_en, v8_detect, "en")
        old_en_v9, pv_old_en_v9 = compare_v7_v8_test.eval_set(live_test_en, v9_store_detect, "en")

        old_all_v7, _ = compare_v7_v8_test.eval_set(live_test, v7_detect, "en")
        old_all_v8, _ = compare_v7_v8_test.eval_set(live_test, v8_detect, "en")
        old_all_v9, _ = compare_v7_v8_test.eval_set(live_test, v9_store_detect, "en")

    # Sanity assertions against recorded v8 live_test metrics.
    assert old_en_v8["hit_segments"] == 17 and old_en_v8["true_segments"] == 30, f"v8 EN mismatch: {old_en_v8}"
    assert de_v8["hit_segments"] == 27 and de_v8["true_segments"] == 35, f"v8 DE mismatch: {de_v8}"
    assert de_v9 == de_v8, "German ml-de-v8 metrics changed unexpectedly!"

    ind_rows = [
        ("live_test_en2 (EN, neu)", "v7 (ml-v7)", en2_v7),
        ("live_test_en2 (EN, neu)", "v8 (ml-v8)", en2_v8),
        ("live_test_en2 (EN, neu)", "**v9 (ml-v9)**", en2_v9),
        ("live_test_en2 früh (<30 s)", "v7 (ml-v7)", en2_early_v7),
        ("live_test_en2 früh (<30 s)", "v8 (ml-v8)", en2_early_v8),
        ("live_test_en2 früh (<30 s)", "**v9 (ml-v9)**", en2_early_v9),
        ("live_test DE", "v7 (keyword-v7)", de_v7),
        ("live_test DE", "**v8/v9 (ml-de-v8)**", de_v9),
        ("Unabhängig gesamt (EN2+DE)", "v7 Store", ind_v7),
        ("Unabhängig gesamt (EN2+DE)", "v8 Store", ind_v8),
        ("Unabhängig gesamt (EN2+DE)", "**v9 Store**", ind_v9),
    ]
    ctrl_rows = [
        ("live_test EN (alt, nicht unabh.)", "v7 (ml-v7)", old_en_v7),
        ("live_test EN (alt, nicht unabh.)", "v8 (ml-v8)", old_en_v8),
        ("live_test EN (alt, nicht unabh.)", "**v9 (ml-v9)**", old_en_v9),
        ("live_test DE (unabhängig)", "**v8/v9 (ml-de-v8)**", de_v9),
        ("live_test gesamt (alt, Kontrolle)", "v7 Store", old_all_v7),
        ("live_test gesamt (alt, Kontrolle)", "v8 Store", old_all_v8),
        ("live_test gesamt (alt, Kontrolle)", "**v9 Store**", old_all_v9),
    ]

    print("\n## Independent Final Measurement (live_test_en2 + live_test DE)\n")
    print(compare_v7_v8_test.format_comparison_table(ind_rows))
    print("\n## Control Measurement on Old live_test (NOTE: old live_test is NO LONGER independent for EN!)\n")
    print(compare_v7_v8_test.format_comparison_table(ctrl_rows))

    print("\n## Diagnostics: videos with overshoot > 10 s on live_test_en2 (v8 vs v9):")
    for label, pv_list in [("v8", pv_en2_v8), ("v9", pv_en2_v9)]:
        overs = []
        for video, detected, res in pv_list:
            max_ov = max(res["overshoots"]) if res["overshoots"] else 0.0
            if max_ov > 10.0:
                overs.append((video["video_id"], video.get("channel"), max_ov, detected, video["sponsor_segments"]))
        print(f"  {label}: {len(overs)} video(s) > 10 s")
        for vid, ch, ov, det, true in overs:
            print(f"    {vid} ({ch}): max_ov={ov:.1f}s det={det} true={true}")

    print("\n## Diagnostics: videos with overshoot > 10 s on old live_test EN (v9):")
    for video, detected, res in pv_old_en_v9:
        max_ov = max(res["overshoots"]) if res["overshoots"] else 0.0
        if max_ov > 10.0:
            print(f"  {video['video_id']} ({video.get('channel')}): max_ov={max_ov:.1f}s det={detected} true={video['sponsor_segments']}")

    print("\n## Candidate test videos (live_test_en2 EN + live_test DE, zero from training/calib):")
    for lang_label, pv_list in [("EN (live_test_en2)", pv_en2_v9), ("DE (live_test DE)", pv_de_v9)]:
        print(f"  [{lang_label}]")
        shown = 0
        for video, detected, res in pv_list:
            max_ov = max(res["overshoots"]) if res["overshoots"] else 0.0
            if res["hit_segment_count"] >= 1 and max_ov <= 2.5 and 1 <= len(detected) <= 2:
                seg = detected[0]
                true_seg = video["sponsor_segments"][0]
                early_tag = " [EARLY <30s]" if true_seg["start"] < 30.0 else ""
                print(
                    f"    {video['video_id']} | {video.get('channel')} | det={seg['start']:.1f}-{seg['end']:.1f}s "
                    f"(all={[(round(x['start'],1), round(x['end'],1)) for x in detected]}) | "
                    f"sb={true_seg['start']:.1f}-{true_seg['end']:.1f}s{early_tag}"
                )
                shown += 1
                if shown >= 8:
                    break

    all_browser_videos = live_test_en2 + live_test + live_calib + live_ref
    total_checked, mismatches = verify_js_parity(all_browser_videos)
    print(f"\n## Python <-> JS end-to-end Store parity: {total_checked - len(mismatches)}/{total_checked} exact matches")
    assert len(mismatches) == 0, f"Parity mismatches: {mismatches[:3]}"

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        out = {
            "en2_v7": en2_v7,
            "en2_v8": en2_v8,
            "en2_v9": en2_v9,
            "en2_early_v7": en2_early_v7,
            "en2_early_v8": en2_early_v8,
            "en2_early_v9": en2_early_v9,
            "de_v7": de_v7,
            "de_v8": de_v8,
            "de_v9": de_v9,
            "ind_v7": ind_v7,
            "ind_v8": ind_v8,
            "ind_v9": ind_v9,
            "old_en_v7": old_en_v7,
            "old_en_v8": old_en_v8,
            "old_en_v9": old_en_v9,
            "old_all_v7": old_all_v7,
            "old_all_v8": old_all_v8,
            "old_all_v9": old_all_v9,
            "parity_checked": total_checked,
            "parity_mismatches": len(mismatches),
        }
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
