"""Python mirror of what the Store extension runs in the browser (extension/detector.js).

v9 / Store 1.0.0 routing:
  - en -> ml-v9 (compact TF-IDF + gated extra features + EN browser HMM + CTA/early guards + direct chapters)
  - de -> ml-de-v8 (German browser-trained TF-IDF + 2-state HMM Viterbi + direct chapters)
  - other -> keyword-v8 (regex anchors + direct chapters)
"""

import keyword_detector
import ml_detector

METHOD_NAME = (
    "store(" + ml_detector.METHOD_NAME + "|" + ml_detector.DE_METHOD_NAME + "|" + keyword_detector.METHOD_NAME + ")"
)
USES_LANGUAGE = True
USES_VIDEO_CONTEXT = True


def detect_segments(snippets, language, chapters=None, video_duration=None):
    if language == "en":
        return ml_detector.detect_segments(snippets, chapters=chapters, video_duration=video_duration)
    if language == "de" and ml_detector.de_model_is_available():
        return ml_detector.detect_de_segments(snippets, chapters=chapters, video_duration=video_duration)
    return keyword_detector.detect_segments(snippets, chapters=chapters, video_duration=video_duration)
