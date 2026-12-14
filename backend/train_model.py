"""Train the sponsor snippet classifier on data/videos/*.json and save it.

Usage (from the backend/ folder):
    python train_model.py

1. Split the videos into train/test (on video level), train, print test metrics.
2. Train again on ALL videos and save the model to models/ml-v1.joblib.
"""

import json
import random
from pathlib import Path

import joblib
import numpy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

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


def print_evaluation(train_videos, test_videos, pipeline):
    test_texts, test_labels = build_texts_and_labels(test_videos)
    predicted_labels = pipeline.predict(test_texts)
    metrics = snippet_metrics(test_labels, predicted_labels)

    print("=== Evaluation on held-out test videos (snippet level) ===")
    print("Train videos:", len(train_videos))
    print("Test videos: ", len(test_videos))
    print("Test snippets:", len(test_labels), "of which sponsor:", sum(test_labels))
    print("Border snippets in test (label likely off by one):", count_label_changes(test_videos))
    print()
    print("True positives: ", metrics["true_positives"])
    print("False positives:", metrics["false_positives"])
    print("False negatives:", metrics["false_negatives"])
    print("Precision: {:.2f}".format(metrics["precision"]))
    print("Recall:    {:.2f}".format(metrics["recall"]))
    print("F1:        {:.2f}".format(metrics["f1"]))
    print()
    print("Top", TOP_WORDS_COUNT, "sponsor words (trained on train videos):")
    for word, weight in top_sponsor_words(pipeline, TOP_WORDS_COUNT):
        print("  {:+.2f}  {}".format(weight, word))


def main():
    videos = load_videos(VIDEOS_DIR)
    if len(videos) < 2:
        print("Need at least 2 videos in", VIDEOS_DIR, "- run collect_dataset.py first.")
        return

    train_videos, test_videos = split_videos(videos, TEST_FRACTION, SPLIT_SEED)
    train_texts, train_labels = build_texts_and_labels(train_videos)
    evaluation_pipeline = train_pipeline(train_texts, train_labels)
    print_evaluation(train_videos, test_videos, evaluation_pipeline)

    # The numbers above describe this setup. For the saved model we use every
    # video, because more data makes a better model for the endpoint.
    all_texts, all_labels = build_texts_and_labels(videos)
    final_pipeline = train_pipeline(all_texts, all_labels)
    ml_detector.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Checked before saving: afterwards the file exists in any case.
    overwrote_existing_model = ml_detector.MODEL_PATH.exists()
    # joblib saves Python objects (here the whole pipeline) to a file.
    joblib.dump(final_pipeline, ml_detector.MODEL_PATH)
    print()
    print("Saved model trained on all", len(videos), "videos to", ml_detector.MODEL_PATH)
    print_version_reminder(overwrote_existing_model)


def print_version_reminder(overwrote_existing_model):
    method_name = ml_detector.METHOD_NAME
    print()
    if overwrote_existing_model:
        print("WARNING: this replaced an existing " + method_name + " model.")
        print("The cache still returns results of the OLD model under '" + method_name + "'.")
    print("If this model is new (more data, other features or parameters), increase")
    print("DETECTOR_VERSION in ml_detector.py (now " + str(ml_detector.DETECTOR_VERSION) + ") and run train_model.py again.")
    print("Results of the new version are then cached separately.")


if __name__ == "__main__":
    main()
