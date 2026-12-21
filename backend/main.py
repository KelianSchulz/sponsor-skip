import math
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

import cache
import embed_detector
import keyword_detector
import ml_detector
import transcript

app = FastAPI(title="Sponsor Skip backend")

# Limits for POST /segments so a broken client cannot exhaust memory or CPU.
MAX_POST_BODY_BYTES = 2 * 1024 * 1024
MAX_SNIPPET_COUNT = 10000
MAX_SNIPPET_TEXT_LENGTH = 2000
MAX_VIDEO_ID_LENGTH = 64
MAX_LANGUAGE_LENGTH = 32

# All detector modules offer the same two things: METHOD_NAME and detect_segments().
# So the endpoint can treat them the same way after picking one.
DETECTORS = {
    "keyword": keyword_detector,
    "ml": ml_detector,
    "embed": embed_detector,
}

# method=auto: which detector to use for which transcript language.
# Rule: highest recall on the language's test set; ties broken by most IoU >= 0.5 hits.
# (Why recall: the button only offers a skip, so a false alarm costs nothing, while a missed ad does.)
# Numbers from evaluate.py (v4, PR #27):
# - en, test split (16 videos): recall keyword-v4 0.43, ml-v4 0.65, embed-v4 0.57 -> ml
# - de, data/eval/de_ext (60 videos, 64 segments): recall ml-v4 0.08, keyword-v4 0.24 (11/64 hits),
#   embed-v4 0.24 (22/64 hits) -> embed (tie on recall, 2x IoU >= 0.5 hits)
AUTO_METHOD_BY_LANGUAGE = {
    "en": "ml",
    "de": "embed",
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
    chapters = fetched.get("chapters")
    video_duration = fetched.get("video_duration")
    kwargs = {}
    if getattr(detector, "USES_VIDEO_CONTEXT", False) and (chapters or video_duration is not None):
        kwargs["chapters"] = chapters
        kwargs["video_duration"] = video_duration
    if getattr(detector, "USES_LANGUAGE", False):
        segments = detector.detect_segments(fetched["snippets"], fetched["language"], **kwargs)
    else:
        segments = detector.detect_segments(fetched["snippets"], **kwargs)
    # An empty list is cached too: "no sponsor found" is a real result.
    cache.save_segments(video_id, detector.METHOD_NAME, segments)
    return build_response(video_id, detector.METHOD_NAME, segments)


class ChapterInput(BaseModel):
    """Optional YouTube chapter passed by the browser extension."""

    title: str = Field(max_length=200)
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)

    @field_validator("start", "end")
    @classmethod
    def chapter_time_finite(cls, value):
        if not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value


class SnippetInput(BaseModel):
    """One transcript snippet sent by the browser extension."""

    text: str = Field(max_length=MAX_SNIPPET_TEXT_LENGTH)
    start: float = Field(ge=0.0)
    duration: float = Field(ge=0.0)

    @field_validator("start", "duration")
    @classmethod
    def must_be_finite(cls, value):
        if not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value


class TranscriptSegmentsRequest(BaseModel):
    """Validated JSON body for POST /segments."""

    video_id: str = Field(min_length=1, max_length=MAX_VIDEO_ID_LENGTH)
    language: str = Field(min_length=1, max_length=MAX_LANGUAGE_LENGTH)
    snippets: list[SnippetInput] = Field(min_length=1, max_length=MAX_SNIPPET_COUNT)
    chapters: list[ChapterInput] = Field(default_factory=list, max_length=200)
    video_duration: float | None = Field(default=None, ge=0.0)

    @field_validator("video_id")
    @classmethod
    def validate_video_id(cls, value):
        cleaned = value.strip()
        if not cleaned or "/" in cleaned or "\\" in cleaned:
            raise ValueError("video_id must be a non-empty YouTube video ID")
        return cleaned

    @field_validator("language")
    @classmethod
    def validate_language(cls, value):
        cleaned = transcript.short_language_code(value.strip())
        if not cleaned:
            raise ValueError("language must not be empty")
        return cleaned


@app.middleware("http")
async def enforce_post_body_limit(request: Request, call_next):
    # Check raw request size before FastAPI parses JSON so huge payloads fail fast with 413.
    if request.method == "POST" and request.url.path == "/segments":
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > MAX_POST_BODY_BYTES:
                    return JSONResponse(status_code=413, content={"detail": "Transcript payload too large"})
            except ValueError:
                pass
        body = await request.body()
        if len(body) > MAX_POST_BODY_BYTES:
            return JSONResponse(status_code=413, content={"detail": "Transcript payload too large"})
    return await call_next(request)


@app.post("/segments")
def post_segments(
    payload: TranscriptSegmentsRequest,
    method: Literal["keyword", "ml", "embed", "auto"] = "auto",
):
    video_id = payload.video_id
    language = payload.language
    cache.save_language(video_id, language)

    if method == "auto":
        detector = choose_detector_for_language(language)
    else:
        detector = DETECTORS[method]
        if detector is not keyword_detector and not detector.model_is_available():
            raise HTTPException(
                status_code=503,
                detail="Model for '" + method + "' not trained yet: run train_model.py",
            )

    cached_segments = cache.get_cached_segments(video_id, detector.METHOD_NAME)
    if cached_segments is not None:
        return build_response(video_id, detector.METHOD_NAME, cached_segments)

    snippets = []
    for item in payload.snippets:
        snippets.append({"text": item.text, "start": item.start, "duration": item.duration})
    chapters = []
    for ch in payload.chapters:
        chapters.append({"title": ch.title, "start": ch.start, "end": ch.end})

    fetched = {
        "language": language,
        "snippets": snippets,
        "chapters": chapters,
        "video_duration": payload.video_duration,
    }
    return detect_and_cache(video_id, detector, fetched)


def build_response(video_id, method, segments):
    # FastAPI turns the returned dict into JSON automatically.
    return {"video_id": video_id, "method": method, "segments": segments}
