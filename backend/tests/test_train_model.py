import json

import embed_detector
import train_model


def make_video(video_id, labelled_texts):
    """labelled_texts: list of (text, is_sponsor) pairs."""
    snippets = []
    for index in range(len(labelled_texts)):
        text, is_sponsor = labelled_texts[index]
        snippets.append({"text": text, "start": index * 3.0, "duration": 3.0, "is_sponsor": is_sponsor})
    return {"video_id": video_id, "sponsor_segments": [], "snippets": snippets}


def make_fake_video(video_id):
    return make_video(
        video_id,
        [
            ("today we look at the engine", False),
            ("the engine is old and slow", False),
            ("we drive to the next town", False),
            ("this video is sponsored by acme", True),
            ("use code skip for a discount", True),
            ("link in the description", True),
            ("back to the engine now", False),
            ("we drive home after that", False),
            ("thanks for watching the video", False),
        ],
    )


def test_split_puts_every_video_in_exactly_one_part():
    videos = []
    for number in range(10):
        videos.append(make_fake_video("video" + str(number)))

    train_videos, test_videos = train_model.split_videos(videos, 0.2, seed=1)

    train_ids = set()
    for video in train_videos:
        train_ids.add(video["video_id"])
    test_ids = set()
    for video in test_videos:
        test_ids.add(video["video_id"])
    assert len(test_ids) == 2
    assert len(train_ids) == 8
    assert train_ids.isdisjoint(test_ids)


def test_split_is_reproducible_with_same_seed():
    videos = []
    for number in range(10):
        videos.append(make_fake_video("video" + str(number)))

    first_train, first_test = train_model.split_videos(videos, 0.2, seed=1)
    second_train, second_test = train_model.split_videos(videos, 0.2, seed=1)

    assert first_test == second_test


def test_labels_match_snippets():
    texts, labels = train_model.build_texts_and_labels([make_fake_video("a")])

    assert len(texts) == 9
    assert labels == [0, 0, 0, 1, 1, 1, 0, 0, 0]


def test_snippet_metrics():
    metrics = train_model.snippet_metrics([1, 1, 0, 0], [1, 0, 1, 0])

    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5


def test_count_label_changes():
    # Labels 0 0 0 1 1 1 0 0 0: one change into the sponsor part, one out of it.
    assert train_model.count_label_changes([make_fake_video("a")]) == 2


def test_trained_pipeline_recognises_sponsor_text():
    videos = [make_fake_video("a"), make_fake_video("b"), make_fake_video("c")]
    texts, labels = train_model.build_texts_and_labels(videos)

    pipeline = train_model.train_pipeline(texts, labels)

    predictions = pipeline.predict(["this video is sponsored by acme use code skip", "the engine is old and slow"])
    assert list(predictions) == [1, 0]


def test_embed_classifier_learns_from_vectors():
    # Hand-made "embeddings": sponsor vectors point one way, the rest the other.
    embeddings = [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]]
    labels = [1, 1, 0, 0]

    classifier = train_model.train_embed_classifier(embeddings, labels)

    assert list(classifier.predict([[0.95, 0.05], [0.05, 0.95]])) == [1, 0]


def test_comparison_table_has_one_row_per_method():
    result = {"threshold": 0.7, "metrics": train_model.snippet_metrics([1, 0], [1, 0]), "f1_at_default": 0.5}

    table = train_model.format_comparison_table({"ml": result, "embed": result})

    lines = table.splitlines()
    assert len(lines) == 3
    assert lines[1].startswith("ml")
    assert lines[2].startswith("embed")
    assert "0.70" in lines[1]


def test_candidate_thresholds():
    thresholds = train_model.candidate_thresholds()

    assert thresholds[0] == 0.05
    assert thresholds[-1] == 0.95
    assert len(thresholds) == 19
    assert 0.15 in thresholds


def test_choose_threshold_prefers_higher_threshold_when_low_scores_are_noise():
    # Two real sponsor snippets at 0.9, three non-sponsor snippets at 0.6.
    # At 0.5 all five count as sponsor (F1 0.57); from 0.65 on only the real ones (F1 1.0).
    true_labels = [1, 1, 0, 0, 0]
    probabilities = [0.9, 0.9, 0.6, 0.6, 0.6]

    assert train_model.choose_threshold(true_labels, probabilities) == 0.65


def test_choose_threshold_takes_first_on_tie():
    # Every threshold from 0.05 to 0.80 gives the same perfect result.
    assert train_model.choose_threshold([1, 0], [0.8, 0.0]) == 0.05


def test_sponsor_column_takes_second_value():
    assert train_model.sponsor_column([[0.9, 0.1], [0.3, 0.7]]) == [0.1, 0.7]


def fake_embed_texts(texts):
    """Stand-in for the real embedding model (no download in tests).

    Sponsor-like texts point one way, everything else the other way.
    """
    vectors = []
    for text in texts:
        if "sponsored" in text or "code" in text or "link" in text:
            vectors.append([1.0, 0.0])
        else:
            vectors.append([0.0, 1.0])
    return vectors


def run_embed_on_fake_videos(monkeypatch, save_model):
    """Run run_embed on fake data and return the list of save calls."""
    save_calls = []

    def fake_save_embed_model(classifier, threshold, thresholds_by_language):
        save_calls.append(threshold)

    def fail_on_dump(*arguments, **keyword_arguments):
        raise AssertionError("joblib.dump must not be called in this test")

    # monkeypatch replaces a function only for the duration of one test.
    monkeypatch.setattr(embed_detector, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(train_model, "save_embed_model", fake_save_embed_model)
    monkeypatch.setattr(train_model.joblib, "dump", fail_on_dump)
    # No language calibration here: that part has its own tests below.
    monkeypatch.setattr(train_model, "CALIBRATION_LANGUAGES", [])

    fit_videos = [make_fake_video("a"), make_fake_video("b")]
    validation_videos = [make_fake_video("c")]
    test_videos = [make_fake_video("d")]
    split_texts, split_labels = train_model.build_split_texts_and_labels(fit_videos, validation_videos, test_videos)

    result = train_model.run_embed(split_texts, split_labels, save_model)
    assert "metrics" in result
    return save_calls


def test_run_embed_without_save_writes_nothing(monkeypatch, capsys):
    save_calls = run_embed_on_fake_videos(monkeypatch, save_model=False)

    assert save_calls == []
    # capsys captures what the code printed.
    printed = capsys.readouterr().out
    assert "Nothing saved. Use --save to write models/" + embed_detector.MODEL_PATH.name in printed


def test_run_embed_with_save_saves_once(monkeypatch, capsys):
    save_calls = run_embed_on_fake_videos(monkeypatch, save_model=True)

    assert len(save_calls) == 1
    assert "Nothing saved" not in capsys.readouterr().out


def test_calibration_folder_is_never_the_test_folder(tmp_path, monkeypatch):
    # Videos only in the test folder data/eval/de: calibration must not see them.
    (tmp_path / "de").mkdir()
    (tmp_path / "de" / "test1.json").write_text('{"snippets": []}')
    monkeypatch.setattr(train_model, "EVAL_DIR", tmp_path)

    assert train_model.load_calibration_videos("de") == []


def write_calibration_videos(folder, videos):
    folder.mkdir(parents=True)
    for video in videos:
        (folder / (video["video_id"] + ".json")).write_text(json.dumps(video))


def test_language_threshold_is_chosen_on_calibration_videos(tmp_path, monkeypatch, capsys):
    write_calibration_videos(tmp_path / "de_calib", [make_fake_video("x"), make_fake_video("y")])
    monkeypatch.setattr(train_model, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(train_model, "CALIBRATION_LANGUAGES", ["de"])
    monkeypatch.setattr(embed_detector, "embed_texts", fake_embed_texts)
    texts, labels = train_model.build_texts_and_labels([make_fake_video("a")])
    classifier = train_model.train_embed_classifier(fake_embed_texts(texts), labels)

    thresholds_by_language = train_model.choose_language_thresholds(classifier, 0.9)

    assert list(thresholds_by_language.keys()) == ["de"]
    assert 0.0 < thresholds_by_language["de"] < 1.0
    assert "Calibration 'de'" in capsys.readouterr().out


def test_language_without_calibration_videos_gets_no_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(train_model, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(train_model, "CALIBRATION_LANGUAGES", ["de"])

    # The classifier is never used when there are no videos, so None is enough.
    assert train_model.choose_language_thresholds(None, 0.9) == {}


def test_saved_model_contains_language_thresholds(tmp_path, monkeypatch):
    model_path = tmp_path / "embed-test.joblib"
    monkeypatch.setattr(embed_detector, "MODEL_PATH", model_path)

    train_model.save_embed_model("classifier", 0.9, {"de": 0.75})

    saved = train_model.joblib.load(model_path)
    assert saved == {"classifier": "classifier", "threshold": 0.9, "thresholds_by_language": {"de": 0.75}}


def test_save_is_refused_when_model_file_exists(tmp_path, capsys):
    model_path = tmp_path / "embed-v9.joblib"
    model_path.write_text("old model")

    assert train_model.must_refuse_save(model_path, force=False) is True
    assert "Refusing to save" in capsys.readouterr().out


def test_save_is_allowed_with_force(tmp_path):
    model_path = tmp_path / "embed-v9.joblib"
    model_path.write_text("old model")

    assert train_model.must_refuse_save(model_path, force=True) is False


def test_save_is_allowed_when_no_model_file_exists(tmp_path):
    assert train_model.must_refuse_save(tmp_path / "embed-v9.joblib", force=False) is False


def test_main_stops_before_training_when_save_is_refused(tmp_path, monkeypatch):
    model_path = tmp_path / "embed-v9.joblib"
    model_path.write_text("old model")
    monkeypatch.setattr(embed_detector, "MODEL_PATH", model_path)
    monkeypatch.setattr("sys.argv", ["train_model.py", "--method", "embed", "--save"])

    def fail_on_load(*arguments, **keyword_arguments):
        raise AssertionError("no videos must be loaded when saving is refused")

    monkeypatch.setattr(train_model, "load_videos", fail_on_load)

    train_model.main()

    assert model_path.read_text() == "old model"
