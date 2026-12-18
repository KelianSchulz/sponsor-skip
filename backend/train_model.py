"""Compare the sponsor snippet classifiers (ml and embed) and optionally save the embed model.

Usage (from the backend/ folder):
    python train_model.py                  # both methods, with comparison; writes nothing
    python train_model.py --method embed   # only one of them
    python train_model.py --save           # also save the embed model
    python train_model.py --save --force   # replace an existing model file of the same version

Without --save the script only measures and prints. This way a quick experiment
can never overwrite the committed model by accident.

1. Split the videos into train/test (on video level), and the train videos
   once more into fit/validation.
2. Per method: train on the fit videos, choose the threshold with the best F1
   on the validation videos. The test videos are never used for this choice.
3. Train on all train videos, evaluate on the test videos with that threshold.
   Both methods use the SAME videos in every step, so the table is a fair comparison.
4. embed only, and only with --save: train on ALL videos, choose an extra
   threshold per language on its calibration videos (see below) and save
   classifier + thresholds to models/embed-v{N}.joblib. ml is measured only;
   models/ml-v3.joblib is never written.

Language thresholds: embed is trained on English only. On German text the
classifier is less sure, so the English threshold (0.90) throws away most
German sponsor reads. So for every language in CALIBRATION_LANGUAGES a second
threshold is chosen with the same rule (best snippet-level F1), on the videos
in data/eval/{language}_calib/. That folder must never be the test set
data/eval/{language}/: a threshold chosen on the test videos would make the
test numbers too good. The thresholds are chosen for the FINAL classifier,
because a threshold only fits the classifier it was chosen for.
"""

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import embed_detector
import ml_detector

VIDEOS_DIR = Path(__file__).parent / "data" / "videos"
EVAL_DIR = Path(__file__).parent / "data" / "eval"
# Languages that get their own embed threshold from data/eval/{language}_calib/.
CALIBRATION_LANGUAGES = ["de"]
TEST_FRACTION = 0.2
SPLIT_SEED = 42
# Taken from the train videos only, so the test videos stay untouched.
VALIDATION_FRACTION = 0.2
VALIDATION_SEED = 7
# The threshold everybody uses without calibration; shown for comparison.
DEFAULT_THRESHOLD = 0.5
TOP_WORDS_COUNT = 20


def load_videos(videos_dir):
    videos = []
    # sorted(): the file order from the file system is not guaranteed, but the
    # split below must be reproducible.
    for json_file in sorted(videos_dir.glob("*.json")):
        videos.append(json.loads(json_file.read_text()))
    return videos


def split_videos(videos, test_fraction, seed):
    """Return (train_videos, test_videos). Every video ends up in exactly one part.

    Splitting by video (not by snippet) matters: snippets of the same video share
    sponsor name, speaker and wording. If they were in both parts, the test would
    partly check things the model has already seen.
    """
    shuffled_videos = list(videos)
    random.Random(seed).shuffle(shuffled_videos)

    test_count = max(1, round(len(shuffled_videos) * test_fraction))
    test_videos = shuffled_videos[:test_count]
    train_videos = shuffled_videos[test_count:]
    return train_videos, test_videos


def build_texts_and_labels(videos):
    """Flatten all videos into one list of texts and one list of 0/1 labels."""
    texts = []
    labels = []
    for video in videos:
        # Per video, so the context window does not cross into the next video.
        video_texts = ml_detector.build_snippet_texts(video["snippets"])
        for index in range(len(video_texts)):
            texts.append(video_texts[index])
            if video["snippets"][index]["is_sponsor"]:
                labels.append(1)
            else:
                labels.append(0)
    return texts, labels


def build_pipeline():
    # A Pipeline chains steps: fit() trains them one after another, predict()
    # runs new text through the same steps. Saving it saves both steps together.
    return Pipeline(
        [
            # Turns text into word weights. ngram_range=(1, 2): single words and
            # word pairs ("use code"). min_df=2: ignore words seen in only one text.
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            # class_weight="balanced": only ~7 % of snippets are sponsor; without it
            # the model could score well by almost always answering "no sponsor".
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]
    )


def train_pipeline(texts, labels):
    pipeline = build_pipeline()
    pipeline.fit(texts, labels)
    return pipeline


def train_embed_classifier(embeddings, labels):
    # The same classifier settings as in build_pipeline(), only the input
    # differs: embedding vectors instead of TF-IDF word weights. No Pipeline
    # needed, because the embedding model is not trained by us.
    classifier = LogisticRegression(class_weight="balanced", max_iter=1000)
    classifier.fit(embeddings, labels)
    return classifier


def count_label_changes(videos):
    """Count snippets directly at a sponsor/non-sponsor border.

    Those are the snippets whose label is most likely off by one (see the
    manual check in PR #3), so this is a rough size of the label noise.
    """
    border_snippets = 0
    for video in videos:
        snippets = video["snippets"]
        for index in range(1, len(snippets)):
            if snippets[index]["is_sponsor"] != snippets[index - 1]["is_sponsor"]:
                border_snippets += 1
    return border_snippets


def snippet_metrics(true_labels, predicted_labels):
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    for index in range(len(true_labels)):
        is_true = true_labels[index] == 1
        is_predicted = predicted_labels[index] == 1
        if is_true and is_predicted:
            true_positives += 1
        elif is_predicted:
            false_positives += 1
        elif is_true:
            false_negatives += 1

    # Precision: of the snippets we call sponsor, how many are sponsor?
    # Recall: of the real sponsor snippets, how many did we find?
    precision = 0.0
    if true_positives + false_positives > 0:
        precision = true_positives / (true_positives + false_positives)
    recall = 0.0
    if true_positives + false_negatives > 0:
        recall = true_positives / (true_positives + false_negatives)
    f1 = 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def candidate_thresholds():
    """Return 0.05, 0.10, ..., 0.95."""
    thresholds = []
    for step in range(1, 20):
        # round(): 0.05 * 3 is 0.15000000000000002 in floating point.
        thresholds.append(round(step * 0.05, 2))
    return thresholds


def labels_at_threshold(sponsor_probabilities, threshold):
    """Turn probabilities into 0/1 labels: sponsor from this threshold on."""
    predicted_labels = []
    for probability in sponsor_probabilities:
        if probability >= threshold:
            predicted_labels.append(1)
        else:
            predicted_labels.append(0)
    return predicted_labels


def choose_threshold(true_labels, sponsor_probabilities):
    """Return the candidate threshold with the best F1 (the first one on a tie).

    Must be called with VALIDATION data. Choosing it on the test data would make
    the test numbers look better than what the model does on new videos.
    """
    best_threshold = None
    best_f1 = -1.0
    for threshold in candidate_thresholds():
        predicted_labels = labels_at_threshold(sponsor_probabilities, threshold)
        f1 = snippet_metrics(true_labels, predicted_labels)["f1"]
        # ">" and not ">=": on a tie the first (lower) threshold stays.
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return best_threshold


def sponsor_column(probability_rows):
    """predict_proba gives [no sponsor, sponsor] per row; keep only the sponsor probability."""
    sponsor_probabilities = []
    for row in probability_rows:
        sponsor_probabilities.append(row[1])
    return sponsor_probabilities


def top_sponsor_words(pipeline, count):
    """Return the words/word pairs that push the prediction most towards "sponsor"."""
    vocabulary = pipeline.named_steps["tfidf"].get_feature_names_out()
    weights = pipeline.named_steps["classifier"].coef_[0]
    # argsort returns the positions that would sort the array (smallest first);
    # [::-1] reverses that, so the largest weights come first.
    positions_by_weight = numpy.argsort(weights)[::-1]

    top_words = []
    for position in positions_by_weight[:count]:
        top_words.append((vocabulary[position], weights[position]))
    return top_words


def print_split_info(fit_videos, validation_videos, test_videos, test_labels):
    print("=== Splits (video level) ===")
    print("Fit videos:       ", len(fit_videos))
    print("Validation videos:", len(validation_videos), "(only for choosing the threshold)")
    print("Test videos:      ", len(test_videos))
    print("Test snippets:", len(test_labels), "of which sponsor:", sum(test_labels))
    print("Border snippets in test (label likely off by one):", count_label_changes(test_videos))


def format_comparison_table(results_by_method):
    """Return a small text table, one row per method.

    results_by_method: {name: {"threshold": ..., "metrics": snippet_metrics(...), "f1_at_default": ...}}
    """
    lines = []
    lines.append(
        "{:<8} {:>9} {:>6} {:>6} {:>6} {:>10} {:>7} {:>5} {:>8}".format(
            "method", "threshold", "TP", "FP", "FN", "precision", "recall", "F1", "F1@0.5"
        )
    )
    for method_name, result in results_by_method.items():
        metrics = result["metrics"]
        lines.append(
            "{:<8} {:>9.2f} {:>6} {:>6} {:>6} {:>10.2f} {:>7.2f} {:>5.2f} {:>8.2f}".format(
                method_name,
                result["threshold"],
                metrics["true_positives"],
                metrics["false_positives"],
                metrics["false_negatives"],
                metrics["precision"],
                metrics["recall"],
                metrics["f1"],
                result["f1_at_default"],
            )
        )
    return "\n".join(lines)


def evaluate_on_test(test_labels, test_sponsor_probabilities, threshold):
    metrics = snippet_metrics(test_labels, labels_at_threshold(test_sponsor_probabilities, threshold))
    default_metrics = snippet_metrics(test_labels, labels_at_threshold(test_sponsor_probabilities, DEFAULT_THRESHOLD))
    return {"threshold": threshold, "metrics": metrics, "f1_at_default": default_metrics["f1"]}


def run_ml(split_texts, split_labels):
    """Calibrate and evaluate TF-IDF. Nothing is saved: ml-v3 stays as it is.

    Saving a calibrated ml model would need a new version (ml-v4), because the
    cache still holds ml-v3 results made with the threshold 0.5.
    """
    fit_pipeline = train_pipeline(split_texts["fit"], split_labels["fit"])
    validation_probabilities = sponsor_column(fit_pipeline.predict_proba(split_texts["validation"]))
    threshold = choose_threshold(split_labels["validation"], validation_probabilities)

    train_texts = split_texts["fit"] + split_texts["validation"]
    train_labels = split_labels["fit"] + split_labels["validation"]
    pipeline = train_pipeline(train_texts, train_labels)
    test_probabilities = sponsor_column(pipeline.predict_proba(split_texts["test"]))

    print()
    print("Top", TOP_WORDS_COUNT, "sponsor words of ml (trained on train videos):")
    for word, weight in top_sponsor_words(pipeline, TOP_WORDS_COUNT):
        print("  {:+.2f}  {}".format(weight, word))

    return evaluate_on_test(split_labels["test"], test_probabilities, threshold)


def run_embed(split_texts, split_labels, save_model):
    """Calibrate and evaluate embedding + LR.

    With save_model=True, also train on all videos, choose the language
    thresholds and save everything together.
    """
    total_count = len(split_texts["fit"]) + len(split_texts["validation"]) + len(split_texts["test"])
    print()
    print("Embedding", total_count, "texts with", embed_detector.EMBEDDING_MODEL_NAME)
    print("(the first run downloads the model, ~0.5 GB)")
    # Encoding is the slow part, so every text is embedded only once and the
    # vectors are reused for every training below.
    fit_embeddings = embed_detector.embed_texts(split_texts["fit"])
    validation_embeddings = embed_detector.embed_texts(split_texts["validation"])
    test_embeddings = embed_detector.embed_texts(split_texts["test"])

    fit_classifier = train_embed_classifier(fit_embeddings, split_labels["fit"])
    validation_probabilities = sponsor_column(fit_classifier.predict_proba(validation_embeddings))
    threshold = choose_threshold(split_labels["validation"], validation_probabilities)

    # numpy.concatenate glues arrays together row by row.
    train_embeddings = numpy.concatenate([fit_embeddings, validation_embeddings])
    train_labels = split_labels["fit"] + split_labels["validation"]
    classifier = train_embed_classifier(train_embeddings, train_labels)
    test_probabilities = sponsor_column(classifier.predict_proba(test_embeddings))
    result = evaluate_on_test(split_labels["test"], test_probabilities, threshold)

    if not save_model:
        print()
        print(nothing_saved_hint())
        return result

    # For the saved model we use every video, because more data makes a better
    # model for the endpoint. The threshold is kept from the validation step.
    all_embeddings = numpy.concatenate([train_embeddings, test_embeddings])
    all_labels = train_labels + split_labels["test"]
    final_classifier = train_embed_classifier(all_embeddings, all_labels)
    print()
    thresholds_by_language = choose_language_thresholds(final_classifier, threshold)
    print()
    save_embed_model(final_classifier, threshold, thresholds_by_language)
    return result


def load_calibration_videos(language):
    videos = []
    calibration_dir = EVAL_DIR / (language + "_calib")
    for json_file in sorted(calibration_dir.glob("*.json")):
        videos.append(json.loads(json_file.read_text()))
    return videos


def calibration_probabilities_and_labels(classifier, videos):
    """Run the embed classifier over all snippets of all videos. Returns (probabilities, labels)."""
    all_probabilities = []
    all_labels = []
    for video in videos:
        # Per video, so the context window never mixes two videos.
        texts, labels = build_texts_and_labels([video])
        probability_rows = classifier.predict_proba(embed_detector.embed_texts(texts))
        all_probabilities.extend(sponsor_column(probability_rows))
        all_labels.extend(labels)
    return all_probabilities, all_labels


def choose_language_thresholds(classifier, default_threshold):
    """Return {language: threshold} for every language that has calibration videos."""
    thresholds_by_language = {}
    for language in CALIBRATION_LANGUAGES:
        videos = load_calibration_videos(language)
        if len(videos) == 0:
            # Not an error: the model then uses the English threshold for this language.
            print("No calibration videos in", EVAL_DIR / (language + "_calib"), "- no own threshold for", language)
            continue

        probabilities, labels = calibration_probabilities_and_labels(classifier, videos)
        threshold = choose_threshold(labels, probabilities)
        metrics = snippet_metrics(labels, labels_at_threshold(probabilities, threshold))
        default_metrics = snippet_metrics(labels, labels_at_threshold(probabilities, default_threshold))
        print("=== Calibration '{}': {} videos, {} snippets, {} sponsor ===".format(
            language, len(videos), len(labels), sum(labels)
        ))
        print("Default threshold {:.2f}: P {:.2f} R {:.2f} F1 {:.2f}".format(
            default_threshold, default_metrics["precision"], default_metrics["recall"], default_metrics["f1"]
        ))
        print("Best for '{}' {:.2f}: P {:.2f} R {:.2f} F1 {:.2f}".format(
            language, threshold, metrics["precision"], metrics["recall"], metrics["f1"]
        ))
        thresholds_by_language[language] = threshold
    return thresholds_by_language


def nothing_saved_hint():
    # Shows the real file name, so the hint stays right after a version bump.
    return "Nothing saved. Use --save to write models/" + embed_detector.MODEL_PATH.name


def must_refuse_save(model_path, force):
    """Return True (and explain why) when saving would replace an existing model without --force.

    Same file name means same METHOD_NAME, and the cache stores results under
    that name. A silently replaced model would mix old and new results.
    """
    if not model_path.exists() or force:
        return False
    print("Refusing to save: " + str(model_path) + " already exists.")
    print("Increase DETECTOR_VERSION in the detector module for a new model,")
    print("or add --force to replace this file on purpose.")
    return True


def save_embed_model(classifier, threshold, thresholds_by_language):
    """Save classifier and thresholds together: they were chosen for exactly this classifier."""
    model_path = embed_detector.MODEL_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)
    # Checked before saving: afterwards the file exists in any case.
    overwrote_existing_model = model_path.exists()
    model = {"classifier": classifier, "threshold": threshold, "thresholds_by_language": thresholds_by_language}
    # joblib saves any Python object, here a dict with all parts.
    joblib.dump(model, model_path)
    print("Saved", model_path, "(threshold {:.2f}, by language {})".format(threshold, thresholds_by_language))
    print_version_reminder(embed_detector, overwrote_existing_model)


def build_split_texts_and_labels(fit_videos, validation_videos, test_videos):
    """Return ({"fit": texts, ...}, {"fit": labels, ...}) for the three parts."""
    split_texts = {}
    split_labels = {}
    parts = [("fit", fit_videos), ("validation", validation_videos), ("test", test_videos)]
    for part_name, part_videos in parts:
        texts, labels = build_texts_and_labels(part_videos)
        split_texts[part_name] = texts
        split_labels[part_name] = labels
    return split_texts, split_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=["ml", "embed", "both"], default="both", help="which method(s) to run")
    # action="store_true": a flag without a value. arguments.save is True when
    # --save is given and False otherwise.
    parser.add_argument("--save", action="store_true", help="save the embed model (default: only measure)")
    parser.add_argument("--force", action="store_true", help="with --save: replace an existing model file of the same version")
    arguments = parser.parse_args()

    # Checked before training, so a forgotten version bump fails in a second,
    # not after minutes of embedding.
    if arguments.save and must_refuse_save(embed_detector.MODEL_PATH, arguments.force):
        return

    videos = load_videos(VIDEOS_DIR)
    if len(videos) < 3:
        print("Need at least 3 videos in", VIDEOS_DIR, "- run collect_dataset.py first.")
        return

    # Same call and seed as before, so the test videos are the same 16 as in
    # earlier runs. The validation part is then taken from the train videos only.
    train_videos, test_videos = split_videos(videos, TEST_FRACTION, SPLIT_SEED)
    fit_videos, validation_videos = split_videos(train_videos, VALIDATION_FRACTION, VALIDATION_SEED)
    split_texts, split_labels = build_split_texts_and_labels(fit_videos, validation_videos, test_videos)
    print_split_info(fit_videos, validation_videos, test_videos, split_labels["test"])

    results_by_method = {}
    if arguments.method in ("ml", "both"):
        results_by_method["ml"] = run_ml(split_texts, split_labels)
    if arguments.method in ("embed", "both"):
        results_by_method["embed"] = run_embed(split_texts, split_labels, arguments.save)

    print()
    print("=== Comparison on the same", len(test_videos), "test videos (snippet level) ===")
    print("threshold: chosen on the validation videos; F1@0.5: same model with the old fixed threshold")
    print(format_comparison_table(results_by_method))


def print_version_reminder(detector_module, overwrote_existing_model):
    method_name = detector_module.METHOD_NAME
    # __name__ of a module is its file name without ".py", e.g. "embed_detector".
    module_file = detector_module.__name__ + ".py"
    if overwrote_existing_model:
        print("WARNING: this replaced an existing " + method_name + " model.")
        print("The cache still returns results of the OLD model under '" + method_name + "'.")
    print("If this model is new (more data, other features or parameters), increase")
    print("DETECTOR_VERSION in " + module_file + " (now " + str(detector_module.DETECTOR_VERSION) + ") and train again.")


if __name__ == "__main__":
    main()
