import json
from pathlib import Path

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

# Local dataset folders checked before hitting YouTube (read-only).
DATA_DIR = Path(__file__).parent / "data"
LOCAL_TRANSCRIPT_ROOTS = [
    DATA_DIR / "eval",
    DATA_DIR / "external",
]


class TranscriptUnavailableError(Exception):
    """The video has no usable transcript (as opposed to a network/blocking problem)."""


class TranscriptBlockedError(Exception):
    """YouTube is blocking our requests (e.g. IP ban). Temporary, unlike TranscriptUnavailableError."""


def short_language_code(language_code):
    """Return the base language: "de-DE" -> "de", "en" -> "en".

    The models are trained per base language; regional variants share one model.
    """
    return language_code.split("-")[0].lower()


def find_local_transcript(video_id, languages):
    """Return a locally saved transcript for video_id if one exists, else None.

    Checks data/eval/* and data/external/ (and its subfolders) read-only so local
    browser tests work without making YouTube requests.
    """
    if not video_id or Path(video_id).name != video_id:
        return None

    for root in LOCAL_TRANSCRIPT_ROOTS:
        if not root.is_dir():
            continue
        candidates = [root / (video_id + ".json")]
        for subfolder in sorted(root.iterdir()):
            if subfolder.is_dir():
                candidates.append(subfolder / (video_id + ".json"))

        for path in candidates:
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            language = short_language_code(data["language"])
            if language not in languages:
                continue
            snippets = []
            for snippet in data["snippets"]:
                snippets.append(
                    {
                        "text": snippet["text"],
                        "start": snippet["start"],
                        "duration": snippet["duration"],
                    }
                )
            return {"language": language, "snippets": snippets}

    return None


def fetch_transcript(video_id, languages=None):
    """Return {"language": "en", "snippets": [{"text", "start", "duration"}, ...]}.

    Plain dicts instead of the library's own objects, so the rest of the code
    (and the tests) do not depend on youtube-transcript-api.

    "language" is the language of the transcript we actually got, not of the
    video: the ML detector needs the model that matches the words it reads.

    "languages" lets the dataset script ask for one language only; the endpoint
    keeps using PREFERRED_LANGUAGES.
    """
    if languages is None:
        languages = PREFERRED_LANGUAGES

    local = find_local_transcript(video_id, languages)
    if local is not None:
        return local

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
    return {"language": short_language_code(fetched.language_code), "snippets": snippets}
