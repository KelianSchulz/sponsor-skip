"""Sponsor detection with multilingual sentence embeddings + Logistic Regression.

Idea (cross-lingual transfer): a multilingual embedding model maps sentences
with the same meaning to similar vectors, whatever the language. "This video is
sponsored by" and "Dieses Video wird gesponsert von" end up close together. So
a classifier trained on English vectors only can still recognise German sponsor
reads. TF-IDF (ml_detector) cannot do that: it only knows the words it has seen.

Snippet windows and the gap/length rules are the same as in ml_detector. The
threshold is not: it is chosen per model on validation videos (train_model.py)
and saved in the model file. German gets its own threshold (also train_model.py),
because the classifier is less sure on German text: on the German calibration
videos the sponsor reads mostly scored 0.5–0.9, below the English threshold 0.90.
"""

from pathlib import Path

import joblib

import ml_detector
import segment_merging

# Own version, independent of ml_detector. Bump it for every newly trained
# classifier or a different embedding model; cache key and file name follow.
DETECTOR_VERSION = 5
METHOD_NAME = "embed-v" + str(DETECTOR_VERSION)

# Only the small Logistic Regression and its threshold are saved here (and
# committed). The embedding model is downloaded from Hugging Face on first use instead.
MODEL_PATH = Path(__file__).parent / "models" / (METHOD_NAME + ".joblib")

# main.py and evaluate.py pass the transcript language only to detectors that
# set this, because the threshold depends on it.
USES_LANGUAGE = True

# Trained on 50+ languages, small enough (~0.5 GB) to run on a laptop CPU.
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# How many texts the model encodes at once. Larger is faster but needs more memory.
EMBEDDING_BATCH_SIZE = 64

# Pull the detected end back slightly (calibrated on de_calib) to reduce overshoot.
END_OFFSET_SECONDS = 3

# Both loaded on first use and then kept, like the model in ml_detector.
_embedding_model = None
_loaded_model = None


class ModelNotAvailableError(Exception):
    """The model file does not exist yet (run train_model.py first)."""


def model_is_available():
    return _loaded_model is not None or MODEL_PATH.exists()


def load_model():
    """Return {"classifier": ..., "threshold": float, "thresholds_by_language": {"de": float}}.

    The thresholds belong to the model: they were calibrated for exactly this
    classifier, and a retrained classifier needs its own. "threshold" is the
    English one; "thresholds_by_language" holds the calibrated ones (both from
    train_model.py) and can be missing or empty when no calibration videos existed.
    """
    global _loaded_model
    if _loaded_model is None:
        if not MODEL_PATH.exists():
            raise ModelNotAvailableError("No model at " + str(MODEL_PATH))
        _loaded_model = joblib.load(MODEL_PATH)
    return _loaded_model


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


def threshold_for_language(model, language):
    """Return the threshold calibrated for this language, or the English default."""
    # .get(key, default) returns the default instead of failing when the key is missing.
    thresholds_by_language = model.get("thresholds_by_language", {})
    if language in thresholds_by_language:
        return thresholds_by_language[language]
    # No own threshold (English, unknown language, or not calibrated yet).
    return model["threshold"]


def detect_segments(snippets, language=None):
    """Return a list of {"start": seconds, "end": seconds} sponsor segments.

    language: "en", "de", ... (the transcript language); None uses the default threshold.
    """
    if len(snippets) == 0:
        return []

    model = load_model()
    texts = ml_detector.build_snippet_texts(snippets)
    embeddings = embed_texts(texts)
    probabilities = model["classifier"].predict_proba(embeddings)
    # Own calibrated threshold, but the same gap/length limits as ml (see module docstring).
    return segment_merging.segments_from_probabilities(
        snippets,
        probabilities,
        threshold_for_language(model, language),
        ml_detector.MAX_GAP_SECONDS,
        ml_detector.MIN_SEGMENT_SECONDS,
        END_OFFSET_SECONDS,
    )
