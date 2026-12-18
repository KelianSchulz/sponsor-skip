import calibrate_language


def test_add_language_threshold_returns_new_dict_and_keeps_input():
    model = {"classifier": "clf", "threshold": 0.9}

    new_model = calibrate_language.add_language_threshold(model, "de", 0.75)

    assert new_model == {"classifier": "clf", "threshold": 0.9, "thresholds_by_language": {"de": 0.75}}
    assert "thresholds_by_language" not in model


def test_add_language_threshold_keeps_other_languages():
    model = {"classifier": "clf", "threshold": 0.9, "thresholds_by_language": {"fr": 0.6}}

    new_model = calibrate_language.add_language_threshold(model, "de", 0.75)

    assert new_model["thresholds_by_language"] == {"fr": 0.6, "de": 0.75}
    assert model["thresholds_by_language"] == {"fr": 0.6}


def test_calibration_folder_is_never_the_test_folder(tmp_path, monkeypatch):
    # Videos only in the test folder data/eval/de: calibration must not see them.
    (tmp_path / "de").mkdir()
    (tmp_path / "de" / "test1.json").write_text('{"snippets": []}')
    monkeypatch.setattr(calibrate_language, "EVAL_DIR", tmp_path)

    assert calibrate_language.load_calibration_videos("de") == []
