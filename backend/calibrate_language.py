"""Calibrate an extra embed threshold for one language on its calibration videos.

Usage (from the backend/ folder):
    python calibrate_language.py --language de          # only print the result
    python calibrate_language.py --language de --save   # write models/embed-v{N}.joblib

Why: embed is trained on English only. On German text the classifier is less
sure, so the English threshold (0.90) throws away most German sponsor reads.
This script keeps the trained classifier unchanged and only picks a second
threshold, with the same rule as train_model.py (best snippet-level F1).

Data: data/eval/{language}_calib/ (e.g. de_calib, collected with
collect_dataset.py). It must never be the test set data/eval/{language}/:
a threshold chosen on the test videos would make the test numbers too good.

Order matters: train_model.py writes a model without language thresholds, so
after retraining, run this script again.
"""

import argparse
import json
from pathlib import Path

import joblib

import embed_detector
import ml_detector
import train_model

EVAL_DIR = Path(__file__).parent / "data" / "eval"


def load_calibration_videos(language):
    videos = []
    calibration_dir = EVAL_DIR / (language + "_calib")
    for json_file in sorted(calibration_dir.glob("*.json")):
        videos.append(json.loads(json_file.read_text()))
    return videos


def sponsor_probabilities_and_labels(classifier, videos):
    """Run the classifier over all snippets of all videos. Returns (probabilities, labels)."""
    all_probabilities = []
    all_labels = []
    for video in videos:
        # Per video, so the context window never mixes two videos.
        texts = ml_detector.build_snippet_texts(video["snippets"])
        probability_rows = classifier.predict_proba(embed_detector.embed_texts(texts))
        all_probabilities.extend(train_model.sponsor_column(probability_rows))
        for snippet in video["snippets"]:
            if snippet["is_sponsor"]:
                all_labels.append(1)
            else:
                all_labels.append(0)
    return all_probabilities, all_labels


def add_language_threshold(model, language, threshold):
    """Return a NEW model dict with the extra threshold; the input stays unchanged."""
    new_model = dict(model)
    thresholds_by_language = dict(model.get("thresholds_by_language", {}))
    thresholds_by_language[language] = threshold
    new_model["thresholds_by_language"] = thresholds_by_language
    return new_model


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--language", required=True, help='language code, e.g. "de"')
    parser.add_argument("--save", action="store_true", help="write the model file (default: only print)")
    parser.add_argument(
        "--from-model",
        type=Path,
        default=None,
        help="model file to read the classifier from (default: the current embed model)",
    )
    arguments = parser.parse_args()

    videos = load_calibration_videos(arguments.language)
    if len(videos) == 0:
        print("No calibration videos in", EVAL_DIR / (arguments.language + "_calib"))
        return

    source_path = arguments.from_model
    if source_path is None:
        source_path = embed_detector.MODEL_PATH
    model = joblib.load(source_path)

    probabilities, labels = sponsor_probabilities_and_labels(model["classifier"], videos)
    threshold = train_model.choose_threshold(labels, probabilities)
    metrics = train_model.snippet_metrics(labels, train_model.labels_at_threshold(probabilities, threshold))
    default_metrics = train_model.snippet_metrics(
        labels, train_model.labels_at_threshold(probabilities, model["threshold"])
    )

    print("Calibration videos:", len(videos), "| snippets:", len(labels), "| sponsor:", sum(labels))
    print("Classifier from:", source_path)
    print(
        "Default threshold {:.2f}: P {:.2f} R {:.2f} F1 {:.2f}".format(
            model["threshold"], default_metrics["precision"], default_metrics["recall"], default_metrics["f1"]
        )
    )
    print(
        "Best for '{}' {:.2f}: P {:.2f} R {:.2f} F1 {:.2f}".format(
            arguments.language, threshold, metrics["precision"], metrics["recall"], metrics["f1"]
        )
    )

    if not arguments.save:
        print("Nothing saved. Use --save to write", embed_detector.MODEL_PATH)
        return
    if source_path.resolve() == embed_detector.MODEL_PATH.resolve():
        # Writing into the file we read from would change a shipped model under
        # the same version, and the cache would mix old and new results.
        print("Refusing to overwrite", source_path, "- increase DETECTOR_VERSION and use --from-model.")
        return
    joblib.dump(add_language_threshold(model, arguments.language, threshold), embed_detector.MODEL_PATH)
    print("Saved", embed_detector.MODEL_PATH)


if __name__ == "__main__":
    main()
