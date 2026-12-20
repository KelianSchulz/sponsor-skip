"""Compare the v5 and v6 detectors on VALIDATION data only (EN validation split + de_calib).

Usage (from the backend/ folder):
    python compare_v5_v6.py
    python compare_v5_v6.py --embedding-cache /path/to/cache   # reuse embeddings between runs

Why validation only: the v6 boundary rules were tuned on exactly these videos,
so this table shows what the tuning did. Test sets (English test split, de_ext)
are measured once with evaluate.py and never used to choose anything.

The v5 code is read from git (commit V5_COMMIT, the last commit before v6) into a
temporary folder and imported under other module names, so v5 and v6 run side by
side in one process with the same videos and the same trained classifiers.

- en_val: ml and embed are trained in memory on the fit videos only
  (same split as train_model.py), so no validation video is in the training data.
- de_calib: the shipped v6 model files (never trained on German videos).
"""

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib

import embed_detector
import evaluate
import keyword_detector
import ml_detector
import segment_merging
import train_model

# Last commit on main before the v6 detectors were merged (PR #44).
V5_COMMIT = "b0e3244"
V5_FILES = ["segment_merging.py", "keyword_detector.py", "ml_detector.py", "embed_detector.py"]
BACKEND_DIR = Path(__file__).parent


def write_v5_files(target_dir):
    """Write the v5 versions of the detector files from git into target_dir."""
    for file_name in V5_FILES:
        # "git show commit:path" prints a file as it was in that commit.
        source = subprocess.run(
            ["git", "show", V5_COMMIT + ":backend/" + file_name],
            cwd=BACKEND_DIR,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        (target_dir / file_name).write_text(source, encoding="utf-8")


def import_from_file(module_name, file_path):
    """Import a .py file under a new module name (importlib = Python's import machinery as functions)."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_v5_detectors(v5_dir):
    """Return (keyword, ml, embed) v5 modules.

    The v5 files do "import segment_merging" and "import ml_detector". While they
    load, those names point to the v5 modules in sys.modules; afterwards the v6
    modules are put back, so the rest of the program keeps using v6.
    """
    real_segment_merging = sys.modules["segment_merging"]
    real_ml_detector = sys.modules["ml_detector"]
    try:
        sys.modules["segment_merging"] = import_from_file("segment_merging_v5", v5_dir / "segment_merging.py")
        keyword_v5 = import_from_file("keyword_detector_v5", v5_dir / "keyword_detector.py")
        ml_v5 = import_from_file("ml_detector_v5", v5_dir / "ml_detector.py")
        sys.modules["ml_detector"] = ml_v5
        embed_v5 = import_from_file("embed_detector_v5", v5_dir / "embed_detector.py")
    finally:
        sys.modules["segment_merging"] = real_segment_merging
        sys.modules["ml_detector"] = real_ml_detector
    return keyword_v5, ml_v5, embed_v5


def summarize_method(videos, detect_function):
    video_results = []
    for video in videos:
        detected_segments = detect_function(video["snippets"])
        video_results.append(evaluate.evaluate_video(detected_segments, video["sponsor_segments"]))
    return evaluate.summarize(video_results)


def compare_on(label, videos, language, versions, ml_model, embed_model):
    """One row per (version, method). versions: list of (version_name, keyword, ml, embed) modules."""
    rows = []
    for version_name, keyword_module, ml_module, embed_module in versions:
        # The detectors only read their model file while _loaded_model is None.
        ml_module._loaded_model = ml_model
        embed_module._loaded_model = embed_model

        def run_embed(snippets, embed_module=embed_module):
            return embed_module.detect_segments(snippets, language)

        rows.append((label, "keyword-" + version_name, summarize_method(videos, keyword_module.detect_segments)))
        rows.append((label, "ml-" + version_name, summarize_method(videos, ml_module.detect_segments)))
        rows.append((label, "embed-" + version_name, summarize_method(videos, run_embed)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--embedding-cache", type=Path, default=None, help="folder to keep embeddings between runs")
    arguments = parser.parse_args()

    videos = train_model.load_videos(train_model.VIDEOS_DIR)
    train_videos, _test_videos = train_model.split_videos(videos, train_model.TEST_FRACTION, train_model.SPLIT_SEED)
    fit_videos, validation_videos = train_model.split_videos(
        train_videos, train_model.VALIDATION_FRACTION, train_model.VALIDATION_SEED
    )
    de_calib_videos = train_model.load_calibration_videos("de")
    print(len(fit_videos), "fit videos,", len(validation_videos), "EN validation videos,", len(de_calib_videos), "de_calib videos")

    shipped_ml_model = joblib.load(ml_detector.MODEL_PATH)
    shipped_embed_model = joblib.load(embed_detector.MODEL_PATH)

    texts, labels = train_model.build_texts_and_labels(fit_videos)
    fit_ml_model = train_model.train_pipeline(texts, labels)
    fit_embeddings = train_model.embed_videos(fit_videos, arguments.embedding_cache)
    # Threshold from the shipped file: it was chosen on these validation videos by train_model.py.
    fit_embed_model = {
        "classifier": train_model.train_embed_classifier(fit_embeddings, labels),
        "threshold": shipped_embed_model["threshold"],
    }

    # TemporaryDirectory deletes the folder again when the "with" block ends.
    with tempfile.TemporaryDirectory() as temp_dir:
        v5_dir = Path(temp_dir)
        write_v5_files(v5_dir)
        keyword_v5, ml_v5, embed_v5 = load_v5_detectors(v5_dir)
        versions = [
            ("v5", keyword_v5, ml_v5, embed_v5),
            ("v6", keyword_detector, ml_detector, embed_detector),
        ]
        rows = []
        rows.extend(compare_on("en_val", validation_videos, "en", versions, fit_ml_model, fit_embed_model))
        rows.extend(compare_on("de_calib", de_calib_videos, "de", versions, shipped_ml_model, shipped_embed_model))

    # Sanity check that v6 really is the current code and not the v5 copy.
    print("current versions:", keyword_detector.METHOD_NAME, ml_detector.METHOD_NAME, embed_detector.METHOD_NAME)
    print("segment_merging module in use:", segment_merging.__file__)
    print()
    print(evaluate.format_summary_table(rows))


if __name__ == "__main__":
    main()
