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


def test_fetch_transcript_returns_language_and_plain_snippets(monkeypatch):
    class FakeApi:
        def fetch(self, video_id, languages):
            return FakeFetchedTranscript("de-AT")

    monkeypatch.setattr(transcript, "YouTubeTranscriptApi", FakeApi)

    assert transcript.fetch_transcript("abc") == {
        "language": "de",
        "snippets": [{"text": "hallo", "start": 0.0, "duration": 2.0}],
    }
