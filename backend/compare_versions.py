"""Compare an old detector version (from git) with the current code on CALIBRATION data only.

Usage (from the backend/ folder):
    python compare_versions.py                               # v5 (b0e3244) vs current
    python compare_versions.py --old-commit a9121db --old-label v6
    python compare_versions.py --embedding-cache /path/to/cache   # reuse embeddings between runs

Calibration data = EN validation split, de_calib and the calibration half of the
live set (evaluate.is_live_calibration_video). Rules may be tuned on these videos,
so this table shows what the tuning did. Test sets (English test split, de_ext,
live_test) are measured with evaluate.py and never used to choose anything.

The old code is read from git into a temporary folder and imported under other
module names, so both versions run side by side in one process with the same
videos and the same trained classifiers.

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

# Default: last commit on main before the v6 detectors were merged (PR #44).
DEFAULT_OLD_COMMIT = "b0e3244"
OLD_FILES = ["segment_merging.py", "keyword_detector.py", "ml_detector.py", "embed_detector.py"]
BACKEND_DIR = Path(__file__).parent


def write_old_files(target_dir, commit):
    """Write the detector files as they were in commit into target_dir."""
    for file_name in OLD_FILES:
        # "git show commit:path" prints a file as it was in that commit.
        source = subprocess.run(
            ["git", "show", commit + ":backend/" + file_name],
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


def load_old_detectors(v5_dir):
    """Return (keyword, ml, embed) modules of the old version.

    The old files do "import segment_merging", "import keyword_detector" and
    "import ml_detector". While they load, those names point to the old modules in
    sys.modules; afterwards the current modules are put back.
    """
    real_modules = {}
    for name in ["segment_merging", "keyword_detector", "ml_detector"]:
        real_modules[name] = sys.modules[name]
    try:
        sys.modules["segment_merging"] = import_from_file("segment_merging_old", v5_dir / "segment_merging.py")
        keyword_old = import_from_file("keyword_detector_old", v5_dir / "keyword_detector.py")
        sys.modules["keyword_detector"] = keyword_old
        ml_old = import_from_file("ml_detector_old", v5_dir / "ml_detector.py")
        sys.modules["ml_detector"] = ml_old
        embed_old = import_from_file("embed_detector_old", v5_dir / "embed_detector.py")
    finally:
        for name in real_modules:
            sys.modules[name] = real_modules[name]
    return keyword_old, ml_old, embed_old


def summarize_method(videos, detect_function):
    video_results = []
    for video in videos:
        detected_segments = detect_function(video["snippets"], video.get("language", "en"))
        video_results.append(evaluate.evaluate_video(detected_segments, video["sponsor_segments"]))
    return evaluate.summarize(video_results)


def load_old_shipped_model(commit, old_module, temp_dir):
    """The model file the old version shipped with (e.g. models/ml-v6.joblib in that commit), or None."""
    relative_path = "backend/models/" + old_module.METHOD_NAME + ".joblib"
    result = subprocess.run(["git", "show", commit + ":" + relative_path], cwd=BACKEND_DIR, capture_output=True)
    if result.returncode != 0:
        return None
    model_file = Path(temp_dir) / (old_module.METHOD_NAME + ".joblib")
    model_file.write_bytes(result.stdout)
    return joblib.load(model_file)


def compare_on(label, videos, language, versions, ml_model, embed_model, ml_model_by_version=None):
    """One row per (version, method). versions: list of (version_name, keyword, ml, embed) modules.

    ml_model_by_version: optional {version_name: model}, so each version runs with the model
    it shipped with (only for sets that use the shipped models).
    """
    rows = []
    for version_name, keyword_module, ml_module, embed_module in versions:
        # The detectors only read their model file while _loaded_model is None.
        ml_module._loaded_model = ml_model
        if ml_model_by_version is not None and ml_model_by_version.get(version_name) is not None:
            ml_module._loaded_model = ml_model_by_version[version_name]
        embed_module._loaded_model = embed_model

        # Default arguments bind the current modules (a closure would see the last loop value).
        def run_keyword(snippets, video_language, keyword_module=keyword_module):
            return keyword_module.detect_segments(snippets)

        def run_ml(snippets, video_language, ml_module=ml_module):
            return ml_module.detect_segments(snippets)

        def run_embed(snippets, video_language, embed_module=embed_module):
            return embed_module.detect_segments(snippets, video_language)

        # What the browser extension runs: en -> ml, other languages -> keyword.
        def run_store(snippets, video_language, keyword_module=keyword_module, ml_module=ml_module):
            if video_language == "en":
                return ml_module.detect_segments(snippets)
            return keyword_module.detect_segments(snippets)

        rows.append((label, "keyword-" + version_name, summarize_method(videos, run_keyword)))
        rows.append((label, "ml-" + version_name, summarize_method(videos, run_ml)))
        rows.append((label, "embed-" + version_name, summarize_method(videos, run_embed)))
        rows.append((label, "store-" + version_name, summarize_method(videos, run_store)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--embedding-cache", type=Path, default=None, help="folder to keep embeddings between runs")
    parser.add_argument("--old-commit", default=DEFAULT_OLD_COMMIT, help="git commit with the old detector code")
    parser.add_argument("--old-label", default="v5", help="name of the old version in the table")
    arguments = parser.parse_args()

    videos = train_model.load_videos(train_model.VIDEOS_DIR)
    train_videos, _test_videos = train_model.split_videos(videos, train_model.TEST_FRACTION, train_model.SPLIT_SEED)
    fit_videos, validation_videos = train_model.split_videos(
        train_videos, train_model.VALIDATION_FRACTION, train_model.VALIDATION_SEED
    )
    de_calib_videos = train_model.load_calibration_videos("de")
    for video in validation_videos:
        video["language"] = "en"
    for video in de_calib_videos:
        video["language"] = "de"
    live_calibration_videos = evaluate.load_live_videos(evaluate.DEFAULT_EVAL_DIR, "calib")
    print(
        len(fit_videos), "fit videos,", len(validation_videos), "EN validation videos,",
        len(de_calib_videos), "de_calib videos,", len(live_calibration_videos), "live_calib videos",
    )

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
        old_dir = Path(temp_dir)
        write_old_files(old_dir, arguments.old_commit)
        keyword_old, ml_old, embed_old = load_old_detectors(old_dir)
        versions = [
            (arguments.old_label, keyword_old, ml_old, embed_old),
            ("new", keyword_detector, ml_detector, embed_detector),
        ]
        # de_calib and live_calib use the shipped models: each version with its own ml file.
        shipped_ml_by_version = {
            arguments.old_label: load_old_shipped_model(arguments.old_commit, ml_old, old_dir),
            "new": shipped_ml_model,
        }
        rows = []
        rows.extend(compare_on("en_val", validation_videos, "en", versions, fit_ml_model, fit_embed_model))
        rows.extend(
            compare_on("de_calib", de_calib_videos, "de", versions, shipped_ml_model, shipped_embed_model, shipped_ml_by_version)
        )
        if len(live_calibration_videos) > 0:
            rows.extend(
                compare_on(
                    "live_calib", live_calibration_videos, "", versions,
                    shipped_ml_model, shipped_embed_model, shipped_ml_by_version,
                )
            )

    # Sanity check that "new" really is the current code and not the old copy.
    print("current versions:", keyword_detector.METHOD_NAME, ml_detector.METHOD_NAME, embed_detector.METHOD_NAME)
    print("segment_merging module in use:", segment_merging.__file__)
    print()
    print(evaluate.format_summary_table(rows))
    print()
    print(evaluate.format_boundary_table(rows))


if __name__ == "__main__":
    main()
