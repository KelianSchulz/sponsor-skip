"""Train the sponsor snippet classifiers (ml and embed) on data/videos/*.json and save them.

Usage (from the backend/ folder):
    python train_model.py                  # both methods, with comparison
    python train_model.py --method embed   # only one of them

1. Split the videos into train/test (on video level). Train each method on the
   SAME train videos and compare them on the SAME test videos.
2. Train again on ALL videos and save the models to models/ml-v{N}.joblib
   and models/embed-v{N}.joblib.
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
TEST_FRACTION = 0.2
SPLIT_SEED = 42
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


def print_split_info(train_videos, test_videos, test_labels):
    print("=== Evaluation on held-out test videos (snippet level) ===")
    print("Train videos:", len(train_videos))
    print("Test videos: ", len(test_videos))
    print("Test snippets:", len(test_labels), "of which sponsor:", sum(test_labels))
    print("Border snippets in test (label likely off by one):", count_label_changes(test_videos))


def format_comparison_table(metrics_by_method):
    """Return a small text table, one row per method. metrics_by_method: {name: snippet_metrics(...)}."""
    lines = []
    lines.append("{:<8} {:>6} {:>6} {:>6} {:>10} {:>7} {:>5}".format("method", "TP", "FP", "FN", "precision", "recall", "F1"))
    for method_name, metrics in metrics_by_method.items():
        lines.append(
            "{:<8} {:>6} {:>6} {:>6} {:>10.2f} {:>7.2f} {:>5.2f}".format(
                method_name,
                metrics["true_positives"],
                metrics["false_positives"],
                metrics["false_negatives"],
                metrics["precision"],
                metrics["recall"],
                metrics["f1"],
            )
        )
    return "\n".join(lines)


def save_model(model, detector_module):
    """Save a trained model to the detector's MODEL_PATH and remind about the version."""
    model_path = detector_module.MODEL_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)
    # Checked before saving: afterwards the file exists in any case.
    overwrote_existing_model = model_path.exists()
    # joblib saves Python objects (pipeline or classifier) to a file.
    joblib.dump(model, model_path)
    print("Saved", model_path)
    print_version_reminder(detector_module, overwrote_existing_model)


def run_ml(train_texts, train_labels, test_texts, test_labels, all_texts, all_labels):
    """Train/evaluate TF-IDF, then train on all videos and save. Returns the test metrics."""
    pipeline = train_pipeline(train_texts, train_labels)
    metrics = snippet_metrics(test_labels, pipeline.predict(test_texts))

    print()
    print("Top", TOP_WORDS_COUNT, "sponsor words of ml (trained on train videos):")
    for word, weight in top_sponsor_words(pipeline, TOP_WORDS_COUNT):
        print("  {:+.2f}  {}".format(weight, word))

    # The test numbers describe this setup. For the saved model we use every
    # video, because more data makes a better model for the endpoint.
    print()
    save_model(train_pipeline(all_texts, all_labels), ml_detector)
    return metrics


def run_embed(train_texts, train_labels, test_texts, test_labels):
    """Train/evaluate embedding + LR, then train on all videos and save. Returns the test metrics."""
    print()
    print("Embedding", len(train_texts) + len(test_texts), "texts with", embed_detector.EMBEDDING_MODEL_NAME)
    print("(the first run downloads the model, ~0.5 GB)")
    # Encoding is the slow part, so every text is embedded only once. The
    # final model reuses the same vectors: train + test together = all videos.
    train_embeddings = embed_detector.embed_texts(train_texts)
    test_embeddings = embed_detector.embed_texts(test_texts)

    classifier = train_embed_classifier(train_embeddings, train_labels)
    metrics = snippet_metrics(test_labels, classifier.predict(test_embeddings))

    # numpy.concatenate glues the two arrays together row by row.
    all_embeddings = numpy.concatenate([train_embeddings, test_embeddings])
    all_labels = list(train_labels) + list(test_labels)
    print()
    save_model(train_embed_classifier(all_embeddings, all_labels), embed_detector)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=["ml", "embed", "both"], default="both", help="which model(s) to train")
    arguments = parser.parse_args()

    videos = load_videos(VIDEOS_DIR)
    if len(videos) < 2:
        print("Need at least 2 videos in", VIDEOS_DIR, "- run collect_dataset.py first.")
        return

    # One split for both methods, so the comparison is fair.
    train_videos, test_videos = split_videos(videos, TEST_FRACTION, SPLIT_SEED)
    train_texts, train_labels = build_texts_and_labels(train_videos)
    test_texts, test_labels = build_texts_and_labels(test_videos)
    all_texts, all_labels = build_texts_and_labels(videos)
    print_split_info(train_videos, test_videos, test_labels)

    metrics_by_method = {}
    if arguments.method in ("ml", "both"):
        metrics_by_method["ml"] = run_ml(train_texts, train_labels, test_texts, test_labels, all_texts, all_labels)
    if arguments.method in ("embed", "both"):
        metrics_by_method["embed"] = run_embed(train_texts, train_labels, test_texts, test_labels)

    print()
    print("=== Comparison on the same", len(test_videos), "test videos (snippet level) ===")
    print(format_comparison_table(metrics_by_method))


def print_version_reminder(detector_module, overwrote_existing_model):
    method_name = detector_module.METHOD_NAME
    # __name__ of a module is its file name without ".py", e.g. "ml_detector".
    module_file = detector_module.__name__ + ".py"
    if overwrote_existing_model:
        print("WARNING: this replaced an existing " + method_name + " model.")
        print("The cache still returns results of the OLD model under '" + method_name + "'.")
    print("If this model is new (more data, other features or parameters), increase")
    print("DETECTOR_VERSION in " + module_file + " (now " + str(detector_module.DETECTOR_VERSION) + ") and train again.")


if __name__ == "__main__":
    main()
