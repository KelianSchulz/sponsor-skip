"""Sponsor detection with multilingual sentence embeddings + Logistic Regression.

Idea (cross-lingual transfer): a multilingual embedding model maps sentences
with the same meaning to similar vectors, whatever the language. "This video is
sponsored by" and "Dieses Video wird gesponsert von" end up close together. So
a classifier trained on English vectors only can still recognise German sponsor
reads. TF-IDF (ml_detector) cannot do that: it only knows the words it has seen.

Snippet windows and segment building are the same as in ml_detector, so a
comparison of the two measures only the difference in the features.
"""

from pathlib import Path

import joblib

import ml_detector
import segment_merging

# Own version, independent of ml_detector. Bump it for every newly trained
# classifier or a different embedding model; cache key and file name follow.
DETECTOR_VERSION = 1
METHOD_NAME = "embed-v" + str(DETECTOR_VERSION)

# Only the small Logistic Regression is saved here (and committed). The
# embedding model is downloaded from Hugging Face on first use instead.
MODEL_PATH = Path(__file__).parent / "models" / (METHOD_NAME + ".joblib")

# Trained on 50+ languages, small enough (~0.5 GB) to run on a laptop CPU.
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# How many texts the model encodes at once. Larger is faster but needs more memory.
EMBEDDING_BATCH_SIZE = 64

# Both loaded on first use and then kept, like the model in ml_detector.
_embedding_model = None
_loaded_classifier = None


class ModelNotAvailableError(Exception):
    """The classifier file does not exist yet (run train_model.py first)."""


def model_is_available():
    return _loaded_classifier is not None or MODEL_PATH.exists()


def load_classifier():
    global _loaded_classifier
    if _loaded_classifier is None:
        if not MODEL_PATH.exists():
            raise ModelNotAvailableError("No model at " + str(MODEL_PATH))
        _loaded_classifier = joblib.load(MODEL_PATH)
    return _loaded_classifier


def load_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        # Imported here instead of at the top: importing torch takes seconds,
        # and the keyword/ml methods and most tests never need it.
        from sentence_transformers import SentenceTransformer

        # The first call downloads the model into the Hugging Face cache
        # (~/.cache/huggingface); later calls load it from there.
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def embed_texts(texts):
    """Return one vector (384 numbers) per text, as a numpy array with one row per text."""
    model = load_embedding_model()
    # A progress bar only for big jobs like training, not for every request.
    show_progress_bar = len(texts) > 1000
    return model.encode(texts, batch_size=EMBEDDING_BATCH_SIZE, show_progress_bar=show_progress_bar)


def detect_segments(snippets):
    """Return a list of {"start": seconds, "end": seconds} sponsor segments."""
    if len(snippets) == 0:
        return []

    classifier = load_classifier()
    texts = ml_detector.build_snippet_texts(snippets)
    embeddings = embed_texts(texts)
    probabilities = classifier.predict_proba(embeddings)
    # Same threshold and gap/length limits as ml on purpose (see module docstring).
    return segment_merging.segments_from_probabilities(
        snippets,
        probabilities,
        ml_detector.SPONSOR_THRESHOLD,
        ml_detector.MAX_GAP_SECONDS,
        ml_detector.MIN_SEGMENT_SECONDS,
    )
