import json

import transcript


class FakeSnippet:
    def __init__(self, text, start, duration):
        self.text = text
        self.start = start
        self.duration = duration


class FakeFetchedTranscript:
    """Stands in for the library's FetchedTranscript: iterable, with a language code."""

    def __init__(self, language_code):
        self.language_code = language_code
        self.snippets = [FakeSnippet("hallo", 0.0, 2.0)]

    def __iter__(self):
        return iter(self.snippets)


def test_short_language_code():
    assert transcript.short_language_code("de-DE") == "de"
    assert transcript.short_language_code("en") == "en"
    assert transcript.short_language_code("EN-GB") == "en"


def test_fetch_transcript_returns_language_and_plain_snippets(monkeypatch, tmp_path):
    class FakeApi:
        def fetch(self, video_id, languages):
            return FakeFetchedTranscript("de-AT")

    monkeypatch.setattr(transcript, "LOCAL_TRANSCRIPT_ROOTS", [tmp_path])
    monkeypatch.setattr(transcript, "YouTubeTranscriptApi", FakeApi)

    assert transcript.fetch_transcript("abc") == {
        "language": "de",
        "snippets": [{"text": "hallo", "start": 0.0, "duration": 2.0}],
    }


def test_fetch_transcript_uses_local_eval_file_without_youtube(monkeypatch, tmp_path):
    eval_dir = tmp_path / "eval" / "de_ext"
    eval_dir.mkdir(parents=True)
    video_data = {
        "video_id": "vid123",
        "language": "de-DE",
        "sponsor_segments": [{"start": 10.0, "end": 30.0}],
        "snippets": [
            {"text": "willkommen", "start": 0.0, "duration": 2.0, "is_sponsor": False},
        ],
    }
    (eval_dir / "vid123.json").write_text(json.dumps(video_data), encoding="utf-8")

    def fail_if_called():
        raise AssertionError("YouTubeTranscriptApi should not be called when local transcript exists")

    monkeypatch.setattr(transcript, "LOCAL_TRANSCRIPT_ROOTS", [tmp_path / "eval", tmp_path / "external"])
    monkeypatch.setattr(transcript, "YouTubeTranscriptApi", fail_if_called)

    assert transcript.fetch_transcript("vid123") == {
        "language": "de",
        "snippets": [{"text": "willkommen", "start": 0.0, "duration": 2.0}],
    }


def test_fetch_transcript_uses_local_external_file_without_youtube(monkeypatch, tmp_path):
    external_dir = tmp_path / "external" / "videos_en"
    external_dir.mkdir(parents=True)
    video_data = {
        "video_id": "ext456",
        "language": "en",
        "snippets": [{"text": "sponsored by", "start": 5.0, "duration": 3.0, "is_sponsor": True}],
    }
    (external_dir / "ext456.json").write_text(json.dumps(video_data), encoding="utf-8")

    def fail_if_called():
        raise AssertionError("YouTubeTranscriptApi should not be called when local transcript exists")

    monkeypatch.setattr(transcript, "LOCAL_TRANSCRIPT_ROOTS", [tmp_path / "eval", tmp_path / "external"])
    monkeypatch.setattr(transcript, "YouTubeTranscriptApi", fail_if_called)

    assert transcript.fetch_transcript("ext456") == {
        "language": "en",
        "snippets": [{"text": "sponsored by", "start": 5.0, "duration": 3.0}],
    }


def test_fetch_transcript_skips_local_file_with_wrong_language(monkeypatch, tmp_path):
    eval_dir = tmp_path / "eval" / "de_ext"
    eval_dir.mkdir(parents=True)
    video_data = {
        "video_id": "vid123",
        "language": "de",
        "snippets": [{"text": "hallo", "start": 0.0, "duration": 2.0}],
    }
    (eval_dir / "vid123.json").write_text(json.dumps(video_data), encoding="utf-8")

    class FakeApi:
        def fetch(self, video_id, languages):
            return FakeFetchedTranscript("en")

    monkeypatch.setattr(transcript, "LOCAL_TRANSCRIPT_ROOTS", [tmp_path / "eval"])
    monkeypatch.setattr(transcript, "YouTubeTranscriptApi", FakeApi)

    assert transcript.fetch_transcript("vid123", languages=["en"]) == {
        "language": "en",
        "snippets": [{"text": "hallo", "start": 0.0, "duration": 2.0}],
    }
