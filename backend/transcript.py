from youtube_transcript_api import (
    InvalidVideoId,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)

# Order matters: the library takes the first language that exists for the video.
PREFERRED_LANGUAGES = ["en", "de"]


class TranscriptUnavailableError(Exception):
    """The video has no usable transcript (as opposed to a network/blocking problem)."""


class TranscriptBlockedError(Exception):
    """YouTube is blocking our requests (e.g. IP ban). Temporary, unlike TranscriptUnavailableError."""


def fetch_transcript(video_id, languages=None):
    """Return the transcript as a list of plain dicts: {"text", "start", "duration"}.

    Plain dicts instead of the library's own objects, so the rest of the code
    (and the tests) do not depend on youtube-transcript-api.

    "languages" lets the dataset script ask for English only; the endpoint
    keeps using PREFERRED_LANGUAGES.
    """
    if languages is None:
        languages = PREFERRED_LANGUAGES

    api = YouTubeTranscriptApi()
    try:
        fetched = api.fetch(video_id, languages=languages)
    except (NoTranscriptFound, TranscriptsDisabled, VideoUnavailable, InvalidVideoId) as error:
        # "raise ... from error" keeps the original exception attached for debugging.
        raise TranscriptUnavailableError(str(error)) from error
    except RequestBlocked as error:
        # Also catches IpBlocked, which is a subclass of RequestBlocked.
        raise TranscriptBlockedError(str(error)) from error

    snippets = []
    for snippet in fetched:
        snippets.append(
            {
                "text": snippet.text,
                "start": snippet.start,
                "duration": snippet.duration,
            }
        )
    return snippets
