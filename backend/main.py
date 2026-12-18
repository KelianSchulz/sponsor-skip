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


# "@app.get(...)" is a decorator: it registers the function below as the handler
# for this URL. "{video_id}" in the path is passed in as the function argument.
# "method" is not in the path, so FastAPI reads it from the query string
# (?method=ml). Literal[...] allows only these values; anything else gets an
# automatic 422 error. The default keeps the extension working unchanged.
@app.get("/segments/{video_id}")
def get_segments(video_id: str, method: Literal["keyword", "ml", "embed"] = "keyword"):
    detector = DETECTORS[method]
    method_name = detector.METHOD_NAME

    cached_segments = cache.get_cached_segments(video_id, method_name)
    if cached_segments is not None:
        return build_response(video_id, method_name, cached_segments)

    # Checked before fetching the transcript, so no YouTube request is wasted.
    # Every detector except the keyword baseline needs a trained model file.
    if detector is not keyword_detector and not detector.model_is_available():
        raise HTTPException(status_code=503, detail="Model for '" + method + "' not trained yet: run train_model.py")

    try:
        fetched = transcript.fetch_transcript(video_id)
    except transcript.TranscriptUnavailableError as error:
        # Not cached on purpose: a transcript may become available later.
        raise HTTPException(status_code=404, detail="No transcript available: " + str(error))
    except transcript.TranscriptBlockedError:
        # 503 = "temporarily unavailable". Not cached: the block usually ends after a while.
        raise HTTPException(status_code=503, detail="YouTube is blocking transcript requests, try again later")

    # Only embed needs the language (its threshold depends on it). keyword
    # covers both languages in one list, ml is English only.
    # getattr(module, name, default) reads a module constant, or the default if it doesn't exist.
    if getattr(detector, "USES_LANGUAGE", False):
        segments = detector.detect_segments(fetched["snippets"], fetched["language"])
    else:
        segments = detector.detect_segments(fetched["snippets"])
    # An empty list is cached too: "no sponsor found" is a real result.
    cache.save_segments(video_id, method_name, segments)
    return build_response(video_id, method_name, segments)


def build_response(video_id, method, segments):
    # FastAPI turns the returned dict into JSON automatically.
    return {"video_id": video_id, "method": method, "segments": segments}
