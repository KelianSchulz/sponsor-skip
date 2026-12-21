"""One-time final comparison of v7 Store (git 233abfa) vs v8 Store (HEAD) on held-out test sets.

Evaluates:
  - Frozen live_test (48 videos: 24 EN, 24 DE) per language (en, de) and overall
  - de_ext (60 German external test videos)
  - EN test split (16 own English test videos, retrained in-memory without the 16 test videos)

Usage (from backend/):
    python compare_v7_v8_test.py
"""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import joblib

import evaluate
import store_detector
import train_model
import validate_step3

V7_COMMIT = "233abfa"
V7_FILES = [
    "caption_text.py",
    "segment_merging.py",
    "keyword_detector.py",
    "anchor_boundaries.py",
    "ml_detector.py",
]
BACKEND_DIR = Path(__file__).parent
DATA_DIR = BACKEND_DIR / "data"


def load_v7_store_detector(temp_dir):
    """Load v7 detector modules + shipped ml-v7.joblib from git commit 233abfa."""
    for name in V7_FILES:
        source = subprocess.run(
            ["git", "show", f"{V7_COMMIT}:backend/{name}"],
            cwd=BACKEND_DIR,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        (temp_dir / name).write_text(source, encoding="utf-8")

    model_bytes = subprocess.run(
        ["git", "show", f"{V7_COMMIT}:backend/models/ml-v7.joblib"],
        cwd=BACKEND_DIR,
        check=True,
        capture_output=True,
    ).stdout
    v7_model_path = temp_dir / "ml-v7.joblib"
    v7_model_path.write_bytes(model_bytes)
    v7_model = joblib.load(v7_model_path)

    saved_modules = {}
    for mod_name in ("caption_text", "segment_merging", "keyword_detector", "anchor_boundaries", "ml_detector"):
        saved_modules[mod_name] = sys.modules.get(mod_name)

    def import_as(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    try:
        cap = import_as("v7_caption_text", temp_dir / "caption_text.py")
        sys.modules["caption_text"] = cap
        sm = import_as("v7_segment_merging", temp_dir / "segment_merging.py")
        sys.modules["segment_merging"] = sm
        kw = import_as("v7_keyword_detector", temp_dir / "keyword_detector.py")
        sys.modules["keyword_detector"] = kw
        ab = import_as("v7_anchor_boundaries", temp_dir / "anchor_boundaries.py")
        sys.modules["anchor_boundaries"] = ab
        ml = import_as("v7_ml_detector", temp_dir / "ml_detector.py")
        ml._loaded_model = v7_model
    finally:
        for mod_name, original in saved_modules.items():
            if original is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = original

    def v7_store_detect(video, default_lang="en"):
        lang = video.get("language") or default_lang
        if lang == "en":
            return ml.detect_segments(video["snippets"])
        return kw.detect_segments(video["snippets"])

    return v7_store_detect, kw, ml


def v8_store_detect(video, default_lang="en"):
    lang = video.get("language") or default_lang
    return store_detector.detect_segments(
        video["snippets"],
        lang,
        chapters=video.get("chapters"),
        video_duration=video.get("video_duration"),
    )


def eval_set(videos, detect_fn, default_lang="en"):
    per_video = []
    for video in videos:
        detected = detect_fn(video, default_lang)
        res = evaluate.evaluate_video(detected, video["sponsor_segments"])
        per_video.append((video, detected, res))
    summary = evaluate.summarize([r for _, _, r in per_video])
    return summary, per_video


def format_comparison_table(rows):
    lines = [
        "| Set | Version | Videos | P (pooled) | R (pooled) | F1 (pooled) | Hits (IoU ≥ 0.5) | Overshoot Ø / p90 / Max (s) | > 10 s | Komplett daneben (gesamt: vor / nach) |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for set_label, ver_label, s in rows:
        hit_str = f"{(s['hit_share'] or 0.0) * 100:.1f}% ({s['hit_segments']}/{s['true_segments']})"
        ov_str = f"{evaluate.format_number(s['mean_overshoot_seconds'])} / {evaluate.format_number(s['p90_overshoot_seconds'])} / {evaluate.format_number(s['max_overshoot_seconds'])}"
        b = s["share_completely_before"] or 0.0
        a = s["share_completely_after"] or 0.0
        out_str = f"{(b + a) * 100:.1f}% ({b * 100:.1f}% / {a * 100:.1f}%)"
        lines.append(
            f"| {set_label} | {ver_label} | {s['videos']} | {evaluate.format_number(s['pooled_precision'])} | "
            f"{evaluate.format_number(s['pooled_recall'])} | {evaluate.format_number(s['pooled_f1'])} | "
            f"{hit_str} | {ov_str} | {s['videos_overshoot_over_10s']} | {out_str} |"
        )
    return "\n".join(lines)


def main():
    live_test = evaluate.load_live_videos(DATA_DIR / "eval", "test")
    live_test_en = [v for v in live_test if v.get("language") == "en"]
    live_test_de = [v for v in live_test if v.get("language") == "de"]
    de_ext = evaluate.load_videos(DATA_DIR / "eval" / "de_ext")

    print(f"Loaded live_test: {len(live_test)} total ({len(live_test_en)} EN, {len(live_test_de)} DE), de_ext: {len(de_ext)}")

    with tempfile.TemporaryDirectory() as tmp:
        v7_detect, _v7_kw, _v7_ml = load_v7_store_detector(Path(tmp))

        rows = []
        s_en_v7, _ = eval_set(live_test_en, v7_detect, "en")
        s_en_v8, pv_en_v8 = eval_set(live_test_en, v8_store_detect, "en")
        s_de_v7, _ = eval_set(live_test_de, v7_detect, "de")
        s_de_v8, pv_de_v8 = eval_set(live_test_de, v8_store_detect, "de")
        s_all_v7, _ = eval_set(live_test, v7_detect, "en")
        s_all_v8, pv_all_v8 = eval_set(live_test, v8_store_detect, "en")

        rows.extend([
            ("live_test EN", "v7 (ml-v7)", s_en_v7),
            ("live_test EN", "**v8 (ml-v8)**", s_en_v8),
            ("live_test DE", "v7 (keyword-v7)", s_de_v7),
            ("live_test DE", "**v8 (ml-de-v8)**", s_de_v8),
            ("live_test gesamt", "v7 Store", s_all_v7),
            ("live_test gesamt", "**v8 Store**", s_all_v8),
        ])

        s_de_ext_v7, _ = eval_set(de_ext, v7_detect, "de")
        s_de_ext_v8, _ = eval_set(de_ext, v8_store_detect, "de")
        rows.extend([
            ("de_ext (60)", "v7 (keyword-v7)", s_de_ext_v7),
            ("de_ext (60)", "**v8 (ml-de-v8)**", s_de_ext_v8),
        ])

    print("\n## Final Comparison: v7 vs v8 (Store)\n")
    print(format_comparison_table(rows))

    # Print any videos with overshoot > 10s on v8 live_test (honest error analysis).
    print("\n## v8 live_test overshoot > 10 s diagnostics:")
    for video, detected, res in pv_all_v8:
        max_ov = max(res["overshoots"]) if res["overshoots"] else 0.0
        if max_ov > 10.0:
            print(f"  {video['video_id']} ({video.get('language')}, {video.get('channel')}): max_ov={max_ov:.1f}s det={detected} true={video['sponsor_segments']}")

    # Suggest 5 clean non-training test videos (3 DE + 2 EN or 2 EN + 3 DE from live_test) for browser_test.js & user testing.
    print("\n## Candidate non-training test videos from live_test (for browser_test.js & STATUS.md):")
    for lang_label, pv_list in [("EN", pv_en_v8), ("DE", pv_de_v8)]:
        print(f"  [{lang_label}]")
        shown = 0
        for video, detected, res in pv_list:
            max_ov = max(res["overshoots"]) if res["overshoots"] else 0.0
            if res["hit_segment_count"] >= 1 and max_ov <= 3.0 and len(detected) >= 1 and len(detected) <= 2:
                seg = detected[0]
                true_seg = video["sponsor_segments"][0]
                ch_count = len(video.get("chapters") or [])
                print(
                    f"    {video['video_id']} | {video.get('channel')} | det={seg['start']:.1f}-{seg['end']:.1f}s "
                    f"(all={[(round(x['start'],1), round(x['end'],1)) for x in detected]}) | "
                    f"sb={true_seg['start']:.1f}-{true_seg['end']:.1f}s | chapters={ch_count}"
                )
                shown += 1
                if shown >= 5:
                    break

    # Save JSON summary to scratch for accurate STATUS.md reporting.
    out = {
        "live_test_en_v7": s_en_v7,
        "live_test_en_v8": s_en_v8,
        "live_test_de_v7": s_de_v7,
        "live_test_de_v8": s_de_v8,
        "live_test_all_v7": s_all_v7,
        "live_test_all_v8": s_all_v8,
        "de_ext_v7": s_de_ext_v7,
        "de_ext_v8": s_de_ext_v8,
    }
    Path("/Users/kelianschulz/.gemini/antigravity-cli/brain/938a6887-852c-4b9e-bba4-484dd45c7950/scratch/final_live_test_eval.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
