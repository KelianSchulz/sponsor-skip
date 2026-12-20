"""Python mirror of what the Store extension runs in the browser (extension/detector.js).

detector.js selectMethodForLanguage(): English -> ml, every other language -> keyword
(German included, GERMAN_DETECTION_ENABLED = true). evaluate.py uses this as the
method "store", so the tables also show exactly what a user of the extension gets.
"""

import keyword_detector
import ml_detector

METHOD_NAME = "store(" + ml_detector.METHOD_NAME + "|" + keyword_detector.METHOD_NAME + ")"
# Tells evaluate.run_detector to pass the transcript language.
USES_LANGUAGE = True


def detect_segments(snippets, language):
    if language == "en":
        return ml_detector.detect_segments(snippets)
    return keyword_detector.detect_segments(snippets)
