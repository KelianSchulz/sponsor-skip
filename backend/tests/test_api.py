import pytest
from fastapi.testclient import TestClient
from youtube_transcript_api import IpBlocked

import cache
import embed_detector
import keyword_detector
import main
import ml_detector
import transcript

# Same shape as the return value of transcript.fetch_transcript().
SPONSOR_TRANSCRIPT = {
    "language": "en",
    "snippets": [
        {"text": "this video is sponsored by Acme", "start": 60.0, "duration": 4.0},
        {"text": "use code SKIP", "start": 70.0, "duration": 4.0},
    ],
}


# A fixture with autouse=True runs before every test in this file.
# "monkeypatch" replaces attributes only for the duration of one test.
@pytest.fixture(autouse=True)
def use_temporary_database(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "test.sqlite3")


@pytest.fixture
def client():
    # TestClient calls the app directly in-process, no real server needed.
    return TestClient(main.app)


def test_returns_detected_segments(client, monkeypatch):
    def fake_fetch_transcript(video_id):
        return SPONSOR_TRANSCRIPT

    monkeypatch.setattr(transcript, "fetch_transcript", fake_fetch_transcript)

    response = client.get("/segments/abc")

    assert response.status_code == 200
    assert response.json() == {
        "video_id": "abc",
        "method": keyword_detector.METHOD_NAME,
        "segments": [{"start": 55.0, "end": 104.0}],
    }


def test_second_request_comes_from_cache(client, monkeypatch):
    fetch_calls = []

    def fake_fetch_transcript(video_id):
        fetch_calls.append(video_id)
        return SPONSOR_TRANSCRIPT

    monkeypatch.setattr(transcript, "fetch_transcript", fake_fetch_transcript)

    first_response = client.get("/segments/abc")
    second_response = client.get("/segments/abc")

    assert first_response.json() == second_response.json()
    assert fetch_calls == ["abc"]


def test_no_transcript_returns_404_and_is_not_cached(client, monkeypatch):
    def fake_fetch_transcript(video_id):
        raise transcript.TranscriptUnavailableError("disabled")

    monkeypatch.setattr(transcript, "fetch_transcript", fake_fetch_transcript)

    response = client.get("/segments/abc")

    assert response.status_code == 404
    assert cache.get_cached_segments("abc", keyword_detector.METHOD_NAME) is None


def test_youtube_block_returns_503_and_is_not_cached(client, monkeypatch):
    def fake_fetch_transcript(video_id):
        raise transcript.TranscriptBlockedError("ip blocked")

    monkeypatch.setattr(transcript, "fetch_transcript", fake_fetch_transcript)

    response = client.get("/segments/abc")

    assert response.status_code == 503
    assert response.json() == {"detail": "YouTube is blocking transcript requests, try again later"}
    assert cache.get_cached_segments("abc", keyword_detector.METHOD_NAME) is None


def test_ip_block_from_library_returns_503(client, monkeypatch):
    # Fakes only the library class, so the real fetch_transcript has to translate the error.
    class BlockedApi:
        def fetch(self, video_id, languages):
            raise IpBlocked(video_id)

    monkeypatch.setattr(transcript, "YouTubeTranscriptApi", BlockedApi)

    response = client.get("/segments/abc")

    assert response.status_code == 503


def use_fake_ml_detector(monkeypatch):
    """Replace the ML model by a fixed answer, so no model file is needed."""

    def fake_detect_segments(snippets):
        return [{"start": 100.0, "end": 130.0}]

    monkeypatch.setattr(ml_detector, "model_is_available", lambda: True)
    monkeypatch.setattr(ml_detector, "detect_segments", fake_detect_segments)


def test_method_ml_uses_ml_detector(client, monkeypatch):
    monkeypatch.setattr(transcript, "fetch_transcript", lambda video_id: SPONSOR_TRANSCRIPT)
    use_fake_ml_detector(monkeypatch)

    response = client.get("/segments/abc?method=ml")

    assert response.status_code == 200
    assert response.json() == {
        "video_id": "abc",
        # Read from the module so a DETECTOR_VERSION bump doesn't break the test.
        "method": ml_detector.METHOD_NAME,
        "segments": [{"start": 100.0, "end": 130.0}],
    }


def test_unknown_method_returns_422(client):
    response = client.get("/segments/abc?method=foo")

    assert response.status_code == 422


def test_keyword_and_ml_results_are_cached_separately(client, monkeypatch):
    monkeypatch.setattr(transcript, "fetch_transcript", lambda video_id: SPONSOR_TRANSCRIPT)
    use_fake_ml_detector(monkeypatch)

    client.get("/segments/abc?method=keyword")
    client.get("/segments/abc?method=ml")

    assert cache.get_cached_segments("abc", keyword_detector.METHOD_NAME) == [{"start": 55.0, "end": 104.0}]
    assert cache.get_cached_segments("abc", ml_detector.METHOD_NAME) == [{"start": 100.0, "end": 130.0}]


def test_missing_model_returns_503_without_fetching_transcript(client, monkeypatch):
    fetch_calls = []

    def fake_fetch_transcript(video_id):
        fetch_calls.append(video_id)
        return SPONSOR_TRANSCRIPT

    monkeypatch.setattr(transcript, "fetch_transcript", fake_fetch_transcript)
    monkeypatch.setattr(ml_detector, "model_is_available", lambda: False)

    response = client.get("/segments/abc?method=ml")

    assert response.status_code == 503
    assert fetch_calls == []


def test_method_embed_uses_embed_detector(client, monkeypatch):
    monkeypatch.setattr(transcript, "fetch_transcript", lambda video_id: SPONSOR_TRANSCRIPT)
    monkeypatch.setattr(embed_detector, "model_is_available", lambda: True)
    monkeypatch.setattr(embed_detector, "detect_segments", lambda snippets, language: [{"start": 61.0, "end": 75.0}])

    response = client.get("/segments/abc?method=embed")

    assert response.status_code == 200
    assert response.json()["method"] == embed_detector.METHOD_NAME
    assert response.json()["segments"] == [{"start": 61.0, "end": 75.0}]
    assert cache.get_cached_segments("abc", embed_detector.METHOD_NAME) == [{"start": 61.0, "end": 75.0}]


def test_missing_embed_model_returns_503(client, monkeypatch):
    monkeypatch.setattr(transcript, "fetch_transcript", lambda video_id: SPONSOR_TRANSCRIPT)
    monkeypatch.setattr(embed_detector, "model_is_available", lambda: False)

    response = client.get("/segments/abc?method=embed")

    assert response.status_code == 503


def test_transcript_language_is_passed_to_embed(client, monkeypatch):
    german_transcript = {"language": "de", "snippets": SPONSOR_TRANSCRIPT["snippets"]}
    monkeypatch.setattr(transcript, "fetch_transcript", lambda video_id: german_transcript)
    monkeypatch.setattr(embed_detector, "model_is_available", lambda: True)
    languages_seen = []

    def fake_detect_segments(snippets, language):
        languages_seen.append(language)
        return []

    monkeypatch.setattr(embed_detector, "detect_segments", fake_detect_segments)

    client.get("/segments/abc?method=embed")

    assert languages_seen == ["de"]


def transcript_in_language(language):
    return {"language": language, "snippets": SPONSOR_TRANSCRIPT["snippets"]}


def test_auto_uses_ml_for_english(client, monkeypatch):
    monkeypatch.setattr(transcript, "fetch_transcript", lambda video_id: transcript_in_language("en"))
    use_fake_ml_detector(monkeypatch)

    response = client.get("/segments/abc?method=auto")

    assert response.status_code == 200
    # The response names the concrete detector, never "auto".
    assert response.json() == {
        "video_id": "abc",
        "method": ml_detector.METHOD_NAME,
        "segments": [{"start": 100.0, "end": 130.0}],
    }
    assert cache.get_cached_segments("abc", ml_detector.METHOD_NAME) == [{"start": 100.0, "end": 130.0}]


def test_auto_uses_embed_for_german(client, monkeypatch):
    monkeypatch.setattr(transcript, "fetch_transcript", lambda video_id: transcript_in_language("de"))
    monkeypatch.setattr(embed_detector, "model_is_available", lambda: True)
    languages_seen = []

    def fake_detect_segments(snippets, language):
        languages_seen.append(language)
        return [{"start": 61.0, "end": 75.0}]

    monkeypatch.setattr(embed_detector, "detect_segments", fake_detect_segments)

    response = client.get("/segments/abc?method=auto")

    assert response.status_code == 200
    assert languages_seen == ["de"]
    assert response.json() == {
        "video_id": "abc",
        "method": embed_detector.METHOD_NAME,
        "segments": [{"start": 61.0, "end": 75.0}],
    }
    assert cache.get_cached_segments("abc", embed_detector.METHOD_NAME) == [{"start": 61.0, "end": 75.0}]


def test_auto_uses_keyword_for_unknown_language(client, monkeypatch):
    monkeypatch.setattr(transcript, "fetch_transcript", lambda video_id: transcript_in_language("fr"))
    use_fake_ml_detector(monkeypatch)

    response = client.get("/segments/abc?method=auto")

    assert response.status_code == 200
    assert response.json()["method"] == keyword_detector.METHOD_NAME


def test_auto_falls_back_to_keyword_when_model_missing(client, monkeypatch):
    monkeypatch.setattr(transcript, "fetch_transcript", lambda video_id: transcript_in_language("en"))
    monkeypatch.setattr(ml_detector, "model_is_available", lambda: False)

    response = client.get("/segments/abc?method=auto")

    assert response.status_code == 200
    assert response.json()["method"] == keyword_detector.METHOD_NAME
    assert response.json()["segments"] == [{"start": 55.0, "end": 104.0}]


def test_auto_fetches_transcript_once_and_then_uses_cache(client, monkeypatch):
    fetch_calls = []

    def fake_fetch_transcript(video_id):
        fetch_calls.append(video_id)
        return transcript_in_language("en")

    monkeypatch.setattr(transcript, "fetch_transcript", fake_fetch_transcript)
    use_fake_ml_detector(monkeypatch)

    first_response = client.get("/segments/abc?method=auto")
    second_response = client.get("/segments/abc?method=auto")

    assert first_response.json() == second_response.json()
    # One fetch for both language and detection; the second request needs none.
    assert fetch_calls == ["abc"]


def test_auto_reuses_result_cached_by_explicit_method(client, monkeypatch):
    fetch_calls = []

    def fake_fetch_transcript(video_id):
        fetch_calls.append(video_id)
        return transcript_in_language("en")

    monkeypatch.setattr(transcript, "fetch_transcript", fake_fetch_transcript)
    use_fake_ml_detector(monkeypatch)

    client.get("/segments/abc?method=ml")
    response = client.get("/segments/abc?method=auto")

    assert response.json()["method"] == ml_detector.METHOD_NAME
    assert fetch_calls == ["abc"]


def test_auto_without_transcript_returns_404(client, monkeypatch):
    def fake_fetch_transcript(video_id):
        raise transcript.TranscriptUnavailableError("disabled")

    monkeypatch.setattr(transcript, "fetch_transcript", fake_fetch_transcript)

    response = client.get("/segments/abc?method=auto")

    assert response.status_code == 404
    assert cache.get_cached_language("abc") is None


def test_post_segments_auto_uses_ml_and_never_calls_youtube(client, monkeypatch):
    fetch_calls = []

    def fail_if_called(video_id):
        fetch_calls.append(video_id)
        raise AssertionError("POST /segments must not fetch from YouTube")

    monkeypatch.setattr(transcript, "fetch_transcript", fail_if_called)
    use_fake_ml_detector(monkeypatch)

    response = client.post(
        "/segments",
        json={
            "video_id": "abc",
            "language": "en-US",
            "snippets": SPONSOR_TRANSCRIPT["snippets"],
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "video_id": "abc",
        "method": ml_detector.METHOD_NAME,
        "segments": [{"start": 100.0, "end": 130.0}],
    }
    assert fetch_calls == []
    assert cache.get_cached_language("abc") == "en"
    assert cache.get_cached_segments("abc", ml_detector.METHOD_NAME) == [{"start": 100.0, "end": 130.0}]


def test_post_segments_german_uses_embed_and_subsequent_get_uses_cache(client, monkeypatch):
    fetch_calls = []
    monkeypatch.setattr(transcript, "fetch_transcript", lambda video_id: fetch_calls.append(video_id))
    monkeypatch.setattr(embed_detector, "model_is_available", lambda: True)
    monkeypatch.setattr(embed_detector, "detect_segments", lambda snippets, language: [{"start": 61.0, "end": 75.0}])

    post_response = client.post(
        "/segments?method=auto",
        json={
            "video_id": "de_vid",
            "language": "de-DE",
            "snippets": SPONSOR_TRANSCRIPT["snippets"],
        },
    )
    get_response = client.get("/segments/de_vid?method=auto")

    assert post_response.status_code == 200
    assert post_response.json()["method"] == embed_detector.METHOD_NAME
    assert get_response.status_code == 200
    assert get_response.json() == post_response.json()
    assert fetch_calls == []


def test_post_segments_rejects_invalid_inputs_with_422(client):
    empty_id = client.post("/segments", json={"video_id": "   ", "language": "en", "snippets": SPONSOR_TRANSCRIPT["snippets"]})
    empty_snippets = client.post("/segments", json={"video_id": "abc", "language": "en", "snippets": []})
    negative_time = client.post(
        "/segments",
        json={"video_id": "abc", "language": "en", "snippets": [{"text": "hi", "start": -1.0, "duration": 2.0}]},
    )
    long_text = client.post(
        "/segments",
        json={
            "video_id": "abc",
            "language": "en",
            "snippets": [{"text": "a" * (main.MAX_SNIPPET_TEXT_LENGTH + 1), "start": 0.0, "duration": 1.0}],
        },
    )

    assert empty_id.status_code == 422
    assert empty_snippets.status_code == 422
    assert negative_time.status_code == 422
    assert long_text.status_code == 422


def test_post_segments_rejects_too_many_snippets_with_422(client):
    snippets = []
    for index in range(main.MAX_SNIPPET_COUNT + 1):
        snippets.append({"text": "x", "start": float(index), "duration": 1.0})

    response = client.post("/segments", json={"video_id": "abc", "language": "en", "snippets": snippets})

    assert response.status_code == 422


def test_post_segments_rejects_oversized_body_with_413(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_POST_BODY_BYTES", 200)

    response = client.post(
        "/segments",
        json={
            "video_id": "abc",
            "language": "en",
            "snippets": [{"text": "x" * 300, "start": 0.0, "duration": 1.0}],
        },
    )

    assert response.status_code == 413
