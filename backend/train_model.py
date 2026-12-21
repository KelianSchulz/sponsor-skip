"""Compare the sponsor snippet classifiers (ml and embed) and optionally save the models.

Usage (from the backend/ folder):
    python train_model.py                  # both methods, with comparison; writes nothing
    python train_model.py --method embed   # only one of them
    python train_model.py --save           # also save the model(s) of the chosen method(s)
    python train_model.py --save --force   # replace an existing model file of the same version
    python train_model.py --external-dir data/external/videos_en   # more English training videos
    python train_model.py --embedding-cache /some/folder           # reuse embeddings between runs

Without --save the script only measures and prints. This way a quick experiment
can never overwrite the committed model by accident.

1. Split the videos into train/test (on video level), and the train videos
   once more into fit/validation.
2. Per method: train on the fit videos, choose the threshold with the best F1
   on the validation videos. The test videos are never used for this choice.
3. Train on all train videos, evaluate on the test videos with that threshold.
   Both methods use the SAME videos in every step, so the table is a fair comparison.
4. Only with --save: train on ALL videos and save the model to
   models/{ml,embed}-v{N}.joblib. ml is saved as the bare Pipeline and keeps
   its fixed threshold (ml_detector.SPONSOR_THRESHOLD); embed also gets an
   extra threshold per language from its calibration videos (see below).

External videos (--external-dir, e.g. converted with convert_external.py) go
into the FIT part only. So the validation and test videos stay exactly the
same as without them, and the test numbers of a run with and without external
data can be compared directly. Before training, check_split_overlaps() stops
the script if an external video is a test video or any video of data/eval/.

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
import hashlib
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


def video_ids_of(videos):
    video_ids = set()
    for video in videos:
        video_ids.add(video["video_id"])
    return video_ids


def eval_folder_video_ids(eval_dir):
    """Return {folder name: set of video ids} for every subfolder of data/eval (de, de_calib, de_ext, ...).

    The ids come from the JSON file names (collect_dataset.py names every file
    after its video) and from video_ids.txt, so a folder whose transcripts are
    not downloaded on this machine is still checked.
    """
    ids_by_folder = {}
    if not eval_dir.is_dir():
        return ids_by_folder
    for folder in sorted(eval_dir.iterdir()):
        if not folder.is_dir():
            continue
        video_ids = set()
        for json_file in folder.glob("*.json"):
            video_ids.add(json_file.stem)
        ids_file = folder / "video_ids.txt"
        if ids_file.exists():
            for line in ids_file.read_text().splitlines():
                if line.strip() != "":
                    video_ids.add(line.strip())
        ids_by_folder[folder.name] = video_ids
    return ids_by_folder


def is_calibration_folder(folder_name):
    return folder_name.endswith("_calib")


def check_split_overlaps(training_ids, test_split_ids, eval_dir):
    """Return a list of problems (empty = fine). No video may be in two of training / calibration / test.

    training_ids: every video the classifier is trained on (incl. external ones).
    test_split_ids: the held-out English test videos of split_videos().
    Every data/eval/{x}_calib folder is calibration, every other data/eval folder is test.
    """
    problems = []
    overlap = training_ids & test_split_ids
    if len(overlap) > 0:
        problems.append("training and English test split share " + str(sorted(overlap)))

    ids_by_folder = eval_folder_video_ids(eval_dir)
    for folder_name, folder_ids in ids_by_folder.items():
        overlap = training_ids & folder_ids
        if len(overlap) > 0:
            problems.append("training and data/eval/" + folder_name + " share " + str(sorted(overlap)))

    # Browser-collected training folders must never overlap test/calibration splits either.
    browser_train_dir = eval_dir.parent / "browser_train"
    if browser_train_dir.is_dir():
        for lang_dir in sorted(browser_train_dir.iterdir()):
            if not lang_dir.is_dir():
                continue
            bt_ids = set()
            for json_file in lang_dir.glob("*.json"):
                bt_ids.add(json_file.stem)
            ids_file = lang_dir / "video_ids.txt"
            if ids_file.exists():
                for line in ids_file.read_text().splitlines():
                    if line.strip() != "":
                        bt_ids.add(line.strip())
            overlap_test = bt_ids & test_split_ids
            if len(overlap_test) > 0:
                problems.append("browser_train/" + lang_dir.name + " and English test split share " + str(sorted(overlap_test)))
            for folder_name, folder_ids in ids_by_folder.items():
                overlap_eval = bt_ids & folder_ids
                if len(overlap_eval) > 0:
                    problems.append(
                        "browser_train/" + lang_dir.name + " and data/eval/" + folder_name + " share " + str(sorted(overlap_eval))
                    )

    # Calibration vs. test: a threshold tuned on a test video makes the test numbers too good.
    for calibration_name, calibration_ids in ids_by_folder.items():
        if not is_calibration_folder(calibration_name):
            continue
        for test_name, test_ids in ids_by_folder.items():
            if is_calibration_folder(test_name):
                continue
            overlap = calibration_ids & test_ids
            if len(overlap) > 0:
                problems.append(
                    "data/eval/" + calibration_name + " and data/eval/" + test_name + " share " + str(sorted(overlap))
                )
    return problems


def remove_duplicate_videos(external_videos, own_videos):
    """Return the external videos that are not already in own_videos (same video id).

    A duplicate would simply count twice in training. That is not a leak, but
    it gives one video double weight, so it is dropped.
    """
    own_ids = video_ids_of(own_videos)
    kept_videos = []
    for video in external_videos:
        if video["video_id"] in own_ids:
            print("External video", video["video_id"], "is already in the own videos - dropped")
            continue
        kept_videos.append(video)
    return kept_videos


def load_external_videos(external_dirs):
    """Load the videos of every --external-dir folder, in a fixed order."""
    external_videos = []
    for external_dir in external_dirs:
        folder_videos = load_videos(external_dir)
        print("External videos in", external_dir, ":", len(folder_videos))
        external_videos.extend(folder_videos)
    return external_videos


def embedding_cache_file(cache_dir, video_id, texts):
    """Return the cache file for these texts of this video.

    The hash covers the embedding model name and every text, so a different
    model, context window or transcript gets a new file instead of stale vectors.
    """
    hasher = hashlib.sha256()
    hasher.update(embed_detector.EMBEDDING_MODEL_NAME.encode("utf-8"))
    for text in texts:
        hasher.update(b"\n")
        hasher.update(text.encode("utf-8"))
    return Path(cache_dir) / (video_id + "-" + hasher.hexdigest()[:16] + ".npy")


def embed_videos(videos, cache_dir=None):
    """Return the embeddings of all snippet texts of the videos, in the order of build_texts_and_labels(videos).

    Embedded one video at a time, so a video embedded once can be reused from
    cache_dir by every later run (train_model.py and evaluate.py). Encoding is
    by far the slowest step. cache_dir=None: no cache.
    """
    rows_per_video = []
    for video_number in range(len(videos)):
        video = videos[video_number]
        texts, labels = build_texts_and_labels([video])
        if len(texts) == 0:
            continue
        if cache_dir is None:
            rows_per_video.append(embed_detector.embed_texts(texts))
            continue

        cache_file = embedding_cache_file(cache_dir, video["video_id"], texts)
        if cache_file.exists():
            rows_per_video.append(numpy.load(cache_file))
            continue
        embeddings = numpy.asarray(embed_detector.embed_texts(texts))
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        numpy.save(cache_file, embeddings)
        rows_per_video.append(embeddings)
        if (video_number + 1) % 25 == 0:
            print("  embedded", video_number + 1, "of", len(videos), "videos")
    return numpy.concatenate(rows_per_video)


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


def run_ml(split_texts, split_labels, save_model=False):
    """Calibrate and evaluate TF-IDF; with save_model=True also train on all videos and save.

    The calibrated threshold is only measured. The saved model is used with
    ml_detector.SPONSOR_THRESHOLD (0.5), like every ml version so far, so a new
    ml version differs from the old one only in its training data.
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

    result = evaluate_on_test(split_labels["test"], test_probabilities, threshold)
    if save_model:
        # Like embed: the saved model uses every video, the test videos included.
        all_texts = train_texts + split_texts["test"]
        all_labels = train_labels + split_labels["test"]
        print()
        save_ml_model(train_pipeline(all_texts, all_labels), len(all_texts))
    return result


def run_embed(split_texts, split_labels, save_model, split_embeddings=None, eval_dir=None):
    """Calibrate and evaluate embedding + LR.

    With save_model=True, also train on all videos, choose the language
    thresholds and save everything together.
    split_embeddings: {"fit": ..., "validation": ..., "test": ...} already
    embedded (e.g. from the cache, see embed_videos); None = embed the texts here.
    eval_dir: where the {language}_calib folders are (None = EVAL_DIR).
    """
    if split_embeddings is None:
        total_count = len(split_texts["fit"]) + len(split_texts["validation"]) + len(split_texts["test"])
        print()
        print("Embedding", total_count, "texts with", embed_detector.EMBEDDING_MODEL_NAME)
        print("(the first run downloads the model, ~0.5 GB)")
        # Encoding is the slow part, so every text is embedded only once and the
        # vectors are reused for every training below.
        split_embeddings = {}
        for part_name in ["fit", "validation", "test"]:
            split_embeddings[part_name] = embed_detector.embed_texts(split_texts[part_name])
    fit_embeddings = split_embeddings["fit"]
    validation_embeddings = split_embeddings["validation"]
    test_embeddings = split_embeddings["test"]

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
    thresholds_by_language = choose_language_thresholds(final_classifier, threshold, eval_dir)
    print()
    save_embed_model(final_classifier, threshold, thresholds_by_language)
    print("Trained on", len(all_labels), "snippets")
    return result


def load_calibration_videos(language, eval_dir=None):
    if eval_dir is None:
        eval_dir = EVAL_DIR
    videos = []
    calibration_dir = eval_dir / (language + "_calib")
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


def choose_language_thresholds(classifier, default_threshold, eval_dir=None):
    """Return {language: threshold} for every language that has calibration videos."""
    if eval_dir is None:
        eval_dir = EVAL_DIR
    thresholds_by_language = {}
    for language in CALIBRATION_LANGUAGES:
        videos = load_calibration_videos(language, eval_dir)
        if len(videos) == 0:
            # Not an error: the model then uses the English threshold for this language.
            print("No calibration videos in", eval_dir / (language + "_calib"), "- no own threshold for", language)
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


def save_ml_model(pipeline, snippet_count):
    """Save the bare Pipeline, the same format as ml-v3, so ml_detector.load_model() keeps working."""
    model_path = ml_detector.MODEL_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)
    overwrote_existing_model = model_path.exists()
    # compress=3: ml-v7 has 2.4 M terms (87 MB raw); compressed it stays under GitHub's 50 MB warning.
    joblib.dump(pipeline, model_path, compress=3)
    print("Saved", model_path, "(trained on", snippet_count, "snippets, used with threshold",
          str(ml_detector.SPONSOR_THRESHOLD) + ")")
    print_version_reminder(ml_detector, overwrote_existing_model)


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
    parser.add_argument("--save", action="store_true", help="save the model(s) of the chosen method(s) (default: only measure)")
    parser.add_argument("--force", action="store_true", help="with --save: replace an existing model file of the same version")
    # action="append": the option can be given several times; the values are collected in a list.
    parser.add_argument(
        "--external-dir", type=Path, action="append", default=[],
        help="folder with extra English training videos (only added to the fit part); can be repeated",
    )
    parser.add_argument("--videos-dir", type=Path, default=VIDEOS_DIR, help="own videos (default: data/videos)")
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR, help="eval/calibration folders (default: data/eval)")
    parser.add_argument("--embedding-cache", type=Path, default=None, help="folder to keep embeddings between runs")
    arguments = parser.parse_args()

    detectors_to_save = []
    if arguments.method in ("ml", "both"):
        detectors_to_save.append(ml_detector)
    if arguments.method in ("embed", "both"):
        detectors_to_save.append(embed_detector)
    # Checked before training, so a forgotten version bump fails in a second,
    # not after minutes of embedding.
    if arguments.save:
        for detector in detectors_to_save:
            if must_refuse_save(detector.MODEL_PATH, arguments.force):
                return

    videos = load_videos(arguments.videos_dir)
    if len(videos) < 3:
        print("Need at least 3 videos in", arguments.videos_dir, "- run collect_dataset.py first.")
        return

    # Same call and seed as before, so the test videos are the same 16 as in
    # earlier runs. The validation part is then taken from the train videos only.
    train_videos, test_videos = split_videos(videos, TEST_FRACTION, SPLIT_SEED)
    fit_videos, validation_videos = split_videos(train_videos, VALIDATION_FRACTION, VALIDATION_SEED)

    external_videos = remove_duplicate_videos(load_external_videos(arguments.external_dir), videos)
    # The test videos are left out on purpose: they are only checked against
    # the external and eval videos here. (With --save they are trained on at
    # the end, like before: the final model uses every own video.)
    training_ids = video_ids_of(train_videos) | video_ids_of(external_videos)
    problems = check_split_overlaps(training_ids, video_ids_of(test_videos), arguments.eval_dir)
    if len(problems) > 0:
        print("Stopped: videos in more than one of training / calibration / test:")
        for problem in problems:
            print("  " + problem)
        return
    if len(external_videos) > 0:
        print("Adding", len(external_videos), "external videos to the fit part")
    fit_videos = fit_videos + external_videos

    split_texts, split_labels = build_split_texts_and_labels(fit_videos, validation_videos, test_videos)
    print_split_info(fit_videos, validation_videos, test_videos, split_labels["test"])

    results_by_method = {}
    if arguments.method in ("ml", "both"):
        results_by_method["ml"] = run_ml(split_texts, split_labels, arguments.save)
    if arguments.method in ("embed", "both"):
        print()
        print("Embedding with", embed_detector.EMBEDDING_MODEL_NAME, "(cache:", str(arguments.embedding_cache) + ")")
        split_embeddings = {
            "fit": embed_videos(fit_videos, arguments.embedding_cache),
            "validation": embed_videos(validation_videos, arguments.embedding_cache),
            "test": embed_videos(test_videos, arguments.embedding_cache),
        }
        results_by_method["embed"] = run_embed(
            split_texts, split_labels, arguments.save, split_embeddings, arguments.eval_dir
        )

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
