"""Sponsor detection with a trained classifier (TF-IDF + Logistic Regression).

Step 2 of v2b only needs build_snippet_texts(): train_model.py imports it, so
training and (in step 3) detection turn snippets into text the exact same way.
"""

from pathlib import Path

# Bump this when the features or the training data change. The cache key and the
# model file name both use it, so an old model never answers for a new one.
DETECTOR_VERSION = 1
METHOD_NAME = "ml-v" + str(DETECTOR_VERSION)

MODEL_PATH = Path(__file__).parent / "models" / (METHOD_NAME + ".joblib")

# A single snippet often has only 3–6 words ("use code"). Adding the neighbours
# gives the classifier enough words to tell a sponsor read from normal talk.
CONTEXT_SNIPPETS = 2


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
