import pytest
from fastapi.testclient import TestClient

import cache
import main
import transcript

SPONSOR_TRANSCRIPT = [
    {"text": "this video is sponsored by Acme", "start": 60.0, "duration": 4.0},
    {"text": "use code SKIP", "start": 70.0, "duration": 4.0},
]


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
        "method": "keyword-v1",
        "segments": [{"start": 60.0, "end": 74.0}],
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
    assert cache.get_cached_segments("abc", "keyword-v1") is None
