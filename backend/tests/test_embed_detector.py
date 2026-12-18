import pytest

import embed_detector
import ml_detector


class FakeEmbeddingModel:
    """Stands in for SentenceTransformer: no download, no torch.

    The "embedding" is one number: 1.0 if the text mentions a sponsor in
    English or German, else 0.0. Enough to check the plumbing around it.
    """

    def encode(self, texts, batch_size, show_progress_bar):
        vectors = []
        for text in texts:
            if "sponsor" in text or "gesponsert" in text:
                vectors.append([1.0])
            else:
                vectors.append([0.0])
        return vectors


class FakeClassifier:
    def predict_proba(self, embeddings):
        rows = []
        for vector in embeddings:
            if vector[0] == 1.0:
                rows.append([0.1, 0.9])
            else:
                rows.append([0.9, 0.1])
        return rows


@pytest.fixture
def fake_models(monkeypatch):
    monkeypatch.setattr(embed_detector, "_embedding_model", FakeEmbeddingModel())
    monkeypatch.setattr(embed_detector, "_loaded_classifier", FakeClassifier())
    # No context window, so each test controls exactly which snippets are hits.
    monkeypatch.setattr(ml_detector, "CONTEXT_SNIPPETS", 0)


def make_timed_snippets(texts_with_start):
    snippets = []
    for text, start in texts_with_start:
        snippets.append({"text": text, "start": start, "duration": 4.0})
    return snippets


def test_method_name_contains_version():
    assert embed_detector.METHOD_NAME == "embed-v" + str(embed_detector.DETECTOR_VERSION)


def test_block_of_sponsor_snippets_becomes_one_segment(fake_models):
    snippets = make_timed_snippets(
        [("intro", 0.0), ("sponsor one", 60.0), ("sponsor two", 64.0), ("sponsor three", 68.0), ("outro", 80.0)]
    )

    assert embed_detector.detect_segments(snippets) == [{"start": 60.0, "end": 72.0}]


def test_german_text_goes_through_the_same_path(fake_models):
    snippets = make_timed_snippets([("gesponsert eins", 10.0), ("gesponsert zwei", 14.0), ("gesponsert drei", 18.0)])

    assert embed_detector.detect_segments(snippets) == [{"start": 10.0, "end": 22.0}]


def test_no_snippets_gives_no_segments(fake_models):
    assert embed_detector.detect_segments([]) == []


def test_missing_classifier_file_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(embed_detector, "_loaded_classifier", None)
    monkeypatch.setattr(embed_detector, "MODEL_PATH", tmp_path / "missing.joblib")

    assert embed_detector.model_is_available() is False
    with pytest.raises(embed_detector.ModelNotAvailableError):
        embed_detector.load_classifier()
