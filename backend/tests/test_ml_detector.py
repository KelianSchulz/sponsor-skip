import pytest

import ml_detector


def make_snippets(texts):
    snippets = []
    for index in range(len(texts)):
        snippets.append({"text": texts[index], "start": index * 2.0, "duration": 2.0})
    return snippets


def test_middle_snippet_gets_two_neighbours_on_each_side():
    snippets = make_snippets(["a", "b", "c", "d", "e"])

    texts = ml_detector.build_snippet_texts(snippets)

    assert texts[2] == "a b c d e"


def test_window_is_cut_at_the_start_and_end_of_the_video():
    snippets = make_snippets(["a", "b", "c", "d", "e"])

    texts = ml_detector.build_snippet_texts(snippets)

    assert texts[0] == "a b c"
    assert texts[4] == "c d e"


def test_one_text_per_snippet():
    snippets = make_snippets(["a", "b"])

    assert len(ml_detector.build_snippet_texts(snippets)) == 2


class FakeModel:
    """Stands in for the trained pipeline: "sponsor" in the text means sponsor."""

    def predict_proba(self, texts):
        rows = []
        for text in texts:
            if "sponsor" in text:
                rows.append([0.1, 0.9])
            else:
                rows.append([0.9, 0.1])
        return rows


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(ml_detector, "_loaded_model", FakeModel())
    # Context makes neighbours of a "sponsor" snippet look like sponsor too.
    # Switched off here so each test controls exactly which snippets are hits.
    monkeypatch.setattr(ml_detector, "CONTEXT_SNIPPETS", 0)


def make_timed_snippets(texts_with_start):
    snippets = []
    for text, start in texts_with_start:
        snippets.append({"text": text, "start": start, "duration": 4.0})
    return snippets


def test_block_of_sponsor_snippets_becomes_one_segment(fake_model):
    snippets = make_timed_snippets(
        [
            ("intro", 0.0),
            ("sponsor one", 60.0),
            ("sponsor two", 64.0),
            ("sponsor three", 68.0),
            ("sponsor four", 72.0),
            ("outro", 80.0),
        ]
    )

    assert ml_detector.detect_segments(snippets) == [{"start": 60.0, "end": 74.0}]


def test_short_single_hit_is_dropped(fake_model):
    snippets = make_timed_snippets([("intro", 0.0), ("sponsor once", 30.0), ("outro", 40.0)])

    assert ml_detector.detect_segments(snippets) == []


def test_missed_snippet_inside_block_is_bridged(fake_model):
    # "product talk" at 64 s is not a hit, but the gap (64–68 s) is below 10 s.
    snippets = make_timed_snippets(
        [("sponsor one", 60.0), ("product talk", 64.0), ("sponsor two", 68.0), ("sponsor three", 72.0)]
    )

    assert ml_detector.detect_segments(snippets) == [{"start": 60.0, "end": 74.0}]


def test_causal_right_edge_trimming_removes_context_smeared_tail(monkeypatch):
    monkeypatch.setattr(ml_detector, "_loaded_model", FakeModel())
    monkeypatch.setattr(ml_detector, "CONTEXT_SNIPPETS", 2)
    # With CONTEXT_SNIPPETS=2, "normal one" and "normal two" inherit "sponsor" from the left,
    # but their causal forward-only window has no "sponsor", so right-edge trimming drops both.
    snippets = make_timed_snippets(
        [
            ("sponsor one", 60.0),
            ("sponsor two", 64.0),
            ("sponsor three", 68.0),
            ("sponsor four", 72.0),
            ("normal one", 76.0),
            ("normal two", 80.0),
            ("normal three", 84.0),
        ]
    )

    assert ml_detector.detect_segments(snippets) == [{"start": 60.0, "end": 74.0}]


def test_no_snippets_gives_no_segments(fake_model):
    assert ml_detector.detect_segments([]) == []


def test_missing_model_file_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(ml_detector, "_loaded_model", None)
    monkeypatch.setattr(ml_detector, "MODEL_PATH", tmp_path / "missing.joblib")

    assert ml_detector.model_is_available() is False
    with pytest.raises(ml_detector.ModelNotAvailableError):
        ml_detector.load_model()
