from typing import Literal

from fastapi import FastAPI, HTTPException

import cache
import embed_detector
import keyword_detector
import ml_detector
import transcript

app = FastAPI(title="Sponsor Skip backend")

# All detector modules offer the same two things: METHOD_NAME and detect_segments().
# So the endpoint can treat them the same way after picking one.
DETECTORS = {
    "keyword": keyword_detector,
    "ml": ml_detector,
    "embed": embed_detector,
}

# method=auto: which detector to use for which transcript language.
# Chosen by pooled segment-level F1 from the README evaluation table (evaluate.py, v3):
# - en, test split (16 videos): keyword-v4 0.44, ml-v3 0.51, embed-v3 0.44 -> ml
# - de, data/eval/de (4 videos): keyword-v4 0.39, ml-v3 0.37, embed-v3 0.20 -> keyword
# Recall matters more than precision for this product (the button only offers a
# skip, the user decides), but F1 is the primary criterion; on recall alone keyword
# would win for en (0.43 vs 0.37), embed for de (0.74, at precision 0.12).
# German is only 4 videos, so this is provisional: update it when the larger
# German evaluation is done. Only this dict has to change.
AUTO_METHOD_BY_LANGUAGE = {
    "en": "ml",
    "de": "keyword",
}
# For languages without evaluation numbers: keyword has no model file that could
# be missing, and its phrase list covers English and German.
AUTO_DEFAULT_METHOD = "keyword"


# "@app.get(...)" is a decorator: it registers the function below as the handler
# for this URL. "{video_id}" in the path is passed in as the function argument.
# "method" is not in the path, so FastAPI reads it from the query string
# (?method=ml). Literal[...] allows only these values; anything else gets an
# automatic 422 error. The default keeps old clients working unchanged.
@app.get("/segments/{video_id}")
def get_segments(video_id: str, method: Literal["keyword", "ml", "embed", "auto"] = "keyword"):
    if method == "auto":
        return get_segments_auto(video_id)

    detector = DETECTORS[method]
    method_name = detector.METHOD_NAME

    cached_segments = cache.get_cached_segments(video_id, method_name)
    if cached_segments is not None:
        return build_response(video_id, method_name, cached_segments)

    # Checked before fetching the transcript, so no YouTube request is wasted.
    # Every detector except the keyword baseline needs a trained model file.
    if detector is not keyword_detector and not detector.model_is_available():
        raise HTTPException(status_code=503, detail="Model for '" + method + "' not trained yet: run train_model.py")

    fetched = fetch_transcript_or_http_error(video_id)
    return detect_and_cache(video_id, detector, fetched)


def get_segments_auto(video_id):
    # The detector depends on the transcript language, so the language must be
    # known before the cache can be asked. It is cached per video, so only the
    # first request for a video needs the transcript to decide.
    fetched = None
    language = cache.get_cached_language(video_id)
    if language is None:
        fetched = fetch_transcript_or_http_error(video_id)
        language = fetched["language"]

    detector = choose_detector_for_language(language)
    # Cached under the concrete detector's name (e.g. "ml-v3"), so method=auto and
    # method=ml share one cache entry and the response shows what really ran.
    cached_segments = cache.get_cached_segments(video_id, detector.METHOD_NAME)
    if cached_segments is not None:
        return build_response(video_id, detector.METHOD_NAME, cached_segments)

    # Reuse the transcript fetched above instead of asking YouTube a second time.
    if fetched is None:
        fetched = fetch_transcript_or_http_error(video_id)
    return detect_and_cache(video_id, detector, fetched)


def choose_detector_for_language(language):
    # dict.get(key, default) returns the default when the key is missing.
    method = AUTO_METHOD_BY_LANGUAGE.get(language, AUTO_DEFAULT_METHOD)
    detector = DETECTORS[method]
    # auto should always give the extension an answer: a missing model file is a
    # setup problem, and keyword needs no model. (An explicit method=ml still
    # answers 503, so the problem stays visible there.)
    if detector is not keyword_detector and not detector.model_is_available():
        return keyword_detector
    return detector


def fetch_transcript_or_http_error(video_id):
    try:
        fetched = transcript.fetch_transcript(video_id)
    except transcript.TranscriptUnavailableError as error:
        # Not cached on purpose: a transcript may become available later.
        raise HTTPException(status_code=404, detail="No transcript available: " + str(error))
    except transcript.TranscriptBlockedError:
        # 503 = "temporarily unavailable". Not cached: the block usually ends after a while.
        raise HTTPException(status_code=503, detail="YouTube is blocking transcript requests, try again later")

    # Remembered for method=auto, whichever method fetched the transcript.
    cache.save_language(video_id, fetched["language"])
    return fetched


def detect_and_cache(video_id, detector, fetched):
    # Only embed needs the language (its threshold depends on it). keyword
    # covers both languages in one list, ml is English only.
    # getattr(module, name, default) reads a module constant, or the default if it doesn't exist.
    if getattr(detector, "USES_LANGUAGE", False):
        segments = detector.detect_segments(fetched["snippets"], fetched["language"])
    else:
        segments = detector.detect_segments(fetched["snippets"])
    # An empty list is cached too: "no sponsor found" is a real result.
    cache.save_segments(video_id, detector.METHOD_NAME, segments)
    return build_response(video_id, detector.METHOD_NAME, segments)


def build_response(video_id, method, segments):
    # FastAPI turns the returned dict into JSON automatically.
    return {"video_id": video_id, "method": method, "segments": segments}
