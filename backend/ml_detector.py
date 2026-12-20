"""Sponsor detection with a trained classifier (TF-IDF + Logistic Regression).

The model is trained by train_model.py. Both use build_snippet_texts(), so
training and detection turn snippets into text the exact same way.
"""

from pathlib import Path

import joblib

import segment_merging

# The ONLY place for the model version. Bump it for every newly trained model
# (more data, new features, new parameters). The cache key (METHOD_NAME) and the
# model file name (MODEL_PATH) are both built from it, so a new version never
# gets cached results of the old one. train_model.py reminds you of this.
DETECTOR_VERSION = 5
METHOD_NAME = "ml-v" + str(DETECTOR_VERSION)

MODEL_PATH = Path(__file__).parent / "models" / (METHOD_NAME + ".joblib")

# A single snippet often has only 3–6 words ("use code"). Adding the neighbours
# gives the classifier enough words to tell a sponsor read from normal talk.
CONTEXT_SNIPPETS = 2

# A snippet counts as sponsor from this predicted probability on.
SPONSOR_THRESHOLD = 0.5

# The model often misses single snippets in the middle of a sponsor read (low
# recall in step 2). Gaps up to this size are bridged so the block stays one segment.
MAX_GAP_SECONDS = 10

# Same limit as for the training labels (collect_dataset.py): shorter blocks are
# almost always single false alarms, not a real sponsor read.
MIN_SEGMENT_SECONDS = 10

# Pull the detected end back slightly (calibrated on EN validation split) because
# the 2-snippet context window and trailing snippet duration can push it past the ad.
END_OFFSET_SECONDS = 4

# Loaded on first use and then kept, so the file is not read on every request.
_loaded_model = None


class ModelNotAvailableError(Exception):
    """The model file does not exist yet (run train_model.py first)."""


def model_is_available():
    return _loaded_model is not None or MODEL_PATH.exists()


def load_model():
    # "global" lets this function assign the module-level variable instead of
    # creating a new local one with the same name.
    global _loaded_model
    if _loaded_model is None:
        if not MODEL_PATH.exists():
            raise ModelNotAvailableError("No model at " + str(MODEL_PATH))
        _loaded_model = joblib.load(MODEL_PATH)
    return _loaded_model


def build_snippet_texts(snippets):
    """Return one text per snippet: the snippet plus CONTEXT_SNIPPETS neighbours on each side.

    Expects the snippets of ONE video, sorted by time, so the context never
    mixes two different videos.
    """
    texts = []
    for index in range(len(snippets)):
        first_index = max(0, index - CONTEXT_SNIPPETS)
        last_index = min(len(snippets) - 1, index + CONTEXT_SNIPPETS)

        window_parts = []
        for window_index in range(first_index, last_index + 1):
            window_parts.append(snippets[window_index]["text"])
        texts.append(" ".join(window_parts))
    return texts


def detect_segments(snippets):
    """Return a list of {"start": seconds, "end": seconds} sponsor segments."""
    if len(snippets) == 0:
        return []

    model = load_model()
    texts = build_snippet_texts(snippets)
    # predict_proba returns one row per text: [probability "no sponsor", probability "sponsor"].
    probabilities = model.predict_proba(texts)
    return segment_merging.segments_from_probabilities(
        snippets,
        probabilities,
        SPONSOR_THRESHOLD,
        MAX_GAP_SECONDS,
        MIN_SEGMENT_SECONDS,
        END_OFFSET_SECONDS,
    )
