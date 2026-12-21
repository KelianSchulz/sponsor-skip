import json
import types

import pytest

import evaluate


def segment(start, end):
    return {"start": start, "end": end}


# --- overlap and IoU ---


def test_interval_overlap_partial():
    assert evaluate.interval_overlap(segment(10, 50), segment(40, 70)) == 10


def test_interval_overlap_contained():
    assert evaluate.interval_overlap(segment(10, 50), segment(20, 30)) == 10


def test_interval_overlap_apart_is_zero():
    assert evaluate.interval_overlap(segment(10, 20), segment(30, 40)) == 0


def test_interval_overlap_touching_is_zero():
    # One ends exactly where the other starts: no second in common.
    assert evaluate.interval_overlap(segment(10, 20), segment(20, 30)) == 0


def test_iou_example_from_docstring():
    # 10 s in common, union 40 + 30 - 10 = 60 s.
    assert evaluate.iou(segment(10, 50), segment(40, 70)) == pytest.approx(10 / 60)


def test_iou_identical_is_one():
    assert evaluate.iou(segment(10, 50), segment(10, 50)) == 1.0


def test_merge_overlapping_segments():
    merged = evaluate.merge_overlapping_segments([segment(40, 70), segment(10, 50), segment(100, 110)])

    assert merged == [segment(10, 70), segment(100, 110)]


# --- F1 ---


def test_f1_by_hand():
    # P = 0.5, R = 1.0 -> 2 * 0.5 * 1.0 / 1.5 = 0.667
    assert evaluate.f1_score(0.5, 1.0) == pytest.approx(2 / 3)


def test_f1_both_zero_is_zero():
    assert evaluate.f1_score(0.0, 0.0) == 0.0


def test_f1_undefined_precision_is_zero():
    assert evaluate.f1_score(None, 0.0) == 0.0


def test_f1_undefined_recall_is_undefined():
    assert evaluate.f1_score(0.0, None) is None
    assert evaluate.f1_score(None, None) is None


# --- one video ---


def test_overlapping_true_segments_are_not_counted_twice():
    # Two SponsorBlock segments for the same ad: 100–160 and 120–180.
    result = evaluate.evaluate_video([segment(100, 180)], [segment(100, 160), segment(120, 180)])

    assert result["overlap_seconds"] == 80
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0
    assert result["true_segment_count"] == 1


def test_precision_recall_and_f1_by_hand():
    # Detected 90–150 (60 s), true 100–180 (80 s), overlap 100–150 = 50 s.
    result = evaluate.evaluate_video([segment(90, 150)], [segment(100, 180)])

    precision = 50 / 60
    recall = 50 / 80
    assert result["precision"] == pytest.approx(precision)
    assert result["recall"] == pytest.approx(recall)
    assert result["f1"] == pytest.approx(2 * precision * recall / (precision + recall))
    # IoU = 50 / (60 + 80 - 50) = 0.56 -> counts as hit.
    assert result["hit_segment_count"] == 1


def test_detection_contained_in_true_segment():
    # Detected 120–140 inside true 100–180: everything skipped is ad, but only a quarter of the ad.
    result = evaluate.evaluate_video([segment(120, 140)], [segment(100, 180)])

    assert result["precision"] == 1.0
    assert result["recall"] == pytest.approx(0.25)
    assert result["hit_segment_count"] == 0


def test_touching_detection_has_no_overlap():
    result = evaluate.evaluate_video([segment(180, 200)], [segment(100, 180)])

    assert result["overlap_seconds"] == 0
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


def test_no_detection_gives_undefined_precision_zero_recall_zero_f1():
    result = evaluate.evaluate_video([], [segment(100, 180)])

    assert result["precision"] is None
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0
    assert result["hit_segment_count"] == 0


def test_no_true_segment_but_detection():
    result = evaluate.evaluate_video([segment(10, 20)], [])

    assert result["precision"] == 0.0
    assert result["recall"] is None
    assert result["f1"] is None
    assert result["true_segment_count"] == 0


def test_no_true_segment_and_no_detection_is_all_undefined():
    result = evaluate.evaluate_video([], [])

    assert result["precision"] is None
    assert result["recall"] is None
    assert result["f1"] is None


def test_huge_detection_has_full_recall_but_no_iou_hit():
    # Skipping the whole 1000 s video finds the ad, but is useless: IoU 80 / 1000.
    result = evaluate.evaluate_video([segment(0, 1000)], [segment(100, 180)])

    assert result["recall"] == 1.0
    assert result["precision"] == pytest.approx(0.08)
    assert result["hit_segment_count"] == 0


# --- summary ---


def test_summarize_mean_skips_undefined_precision_and_counts_no_detection():
    with_detection = evaluate.evaluate_video([segment(100, 180)], [segment(100, 180)])
    without_detection = evaluate.evaluate_video([], [segment(100, 180)])

    summary = evaluate.summarize([with_detection, without_detection])

    assert summary["videos_without_detection"] == 1
    assert summary["mean_precision"] == 1.0
    assert summary["mean_recall"] == 0.5
    assert summary["mean_f1"] == 0.5
    assert summary["pooled_recall"] == 0.5
    assert summary["hit_share"] == 0.5


def test_summarize_with_mixed_defined_and_undefined_values():
    perfect = evaluate.evaluate_video([segment(100, 180)], [segment(100, 180)])
    ad_free_with_false_alarm = evaluate.evaluate_video([segment(0, 80)], [])
    ad_free_quiet = evaluate.evaluate_video([], [])

    summary = evaluate.summarize([perfect, ad_free_with_false_alarm, ad_free_quiet])

    assert summary["videos"] == 3
    assert summary["videos_without_true_segment"] == 2
    assert summary["videos_without_detection"] == 1
    # Precision: (1.0 + 0.0) / 2, the all-undefined video is left out.
    assert summary["mean_precision"] == 0.5
    # Recall and F1 are only defined for the video with an ad.
    assert summary["mean_recall"] == 1.0
    assert summary["mean_f1"] == 1.0
    # Pooled: 80 s overlap / 160 s detected, 80 s overlap / 80 s true.
    assert summary["pooled_precision"] == 0.5
    assert summary["pooled_recall"] == 1.0
    assert summary["pooled_f1"] == pytest.approx(2 * 0.5 * 1.0 / 1.5)


def test_summarize_only_ad_free_videos_does_not_crash():
    summary = evaluate.summarize([evaluate.evaluate_video([], [])])

    assert summary["mean_recall"] is None
    assert summary["pooled_f1"] is None
    assert summary["hit_share"] is None


def test_summary_table_has_header_and_one_row_per_entry():
    summary = evaluate.summarize([evaluate.evaluate_video([], [segment(0, 20)])])

    table = evaluate.format_summary_table([("de", "embed", summary)])

    lines = table.splitlines()
    assert len(lines) == 3
    assert lines[2].startswith("| de | embed | 1 | 0 | 1 | – | 0.00 | 0.00 |")
    assert "Overshoot (s)" in lines[0]


def test_overshoot_metrics_measures_only_positive_end_overshoot():
    # First detection ends 12 s after true end; second ends 5 s before true end (0 overshoot).
    # Unmatched false alarm (200-220) is ignored.
    overshoot_sum, matched = evaluate.overshoot_metrics(
        [segment(10, 62), segment(100, 145), segment(200, 220)],
        [segment(15, 50), segment(100, 150)],
    )
    assert matched == 2
    assert overshoot_sum == 12.0


def test_summarize_mean_overshoot_seconds():
    v1 = evaluate.evaluate_video([segment(10, 60)], [segment(15, 50)])  # 10s overshoot
    v2 = evaluate.evaluate_video([segment(100, 140)], [segment(100, 150)])  # 0s overshoot
    v3 = evaluate.evaluate_video([], [segment(0, 20)])  # no match

    summary = evaluate.summarize([v1, v2, v3])
    assert summary["mean_overshoot_seconds"] == pytest.approx(5.0)
    assert summary["p90_overshoot_seconds"] == pytest.approx(9.0)
    assert summary["max_overshoot_seconds"] == pytest.approx(10.0)
    assert summary["videos_overshoot_over_10s"] == 0


def test_summarize_overshoot_p90_max_and_videos_over_10s():
    # Video 1 has two segments: 12 s and 18 s overshoot -> counts once in videos_overshoot_over_10s.
    v1 = evaluate.evaluate_video(
        [segment(10, 62), segment(100, 168)],
        [segment(15, 50), segment(100, 150)],
    )
    # Video 2 has 0 s overshoot; Video 3 has 4 s overshoot; Video 4 has 10.5 s overshoot.
    v2 = evaluate.evaluate_video([segment(10, 45)], [segment(10, 50)])
    v3 = evaluate.evaluate_video([segment(10, 54)], [segment(10, 50)])
    v4 = evaluate.evaluate_video([segment(10, 60.5)], [segment(10, 50)])

    summary = evaluate.summarize([v1, v2, v3, v4])
    # Sorted overshoots: [0.0, 4.0, 10.5, 12.0, 18.0] -> p90 at index 0.9 * 4 = 3.6 -> 12 + 0.6 * 6 = 15.6.
    assert summary["p90_overshoot_seconds"] == pytest.approx(15.6)
    assert summary["max_overshoot_seconds"] == pytest.approx(18.0)
    assert summary["videos_overshoot_over_10s"] == 2

    table = evaluate.format_summary_table([("de", "keyword", summary)])
    header = table.splitlines()[0]
    assert "Overshoot p90 (s)" in header
    assert "Overshoot max (s)" in header
    assert "Videos > 10s overshoot" in header
    assert "| 15.60 | 18.00 | 2 |" in table.splitlines()[2]


def test_percentile_value_handles_empty_and_single():
    assert evaluate.percentile_value([], 90) is None
    assert evaluate.percentile_value([7.5], 90) == pytest.approx(7.5)


# --- run_detector ---


def make_fake_detector(uses_language):
    """A stand-in module that records how detect_segments was called."""
    # types.SimpleNamespace: a simple object you can hang any attributes on, like a tiny module.
    detector = types.SimpleNamespace(METHOD_NAME="fake-v1", calls=[])

    if uses_language:
        detector.USES_LANGUAGE = True

        def detect_segments(snippets, language):
            detector.calls.append(language)
            return []

    else:

        def detect_segments(snippets):
            detector.calls.append("no language")
            return []

    detector.detect_segments = detect_segments
    return detector


def test_run_detector_passes_language_when_detector_uses_it():
    detector = make_fake_detector(uses_language=True)

    evaluate.run_detector(detector, [], "de")

    assert detector.calls == ["de"]


def test_run_detector_without_uses_language_gets_only_snippets():
    detector = make_fake_detector(uses_language=False)

    evaluate.run_detector(detector, [], "de")

    assert detector.calls == ["no language"]


# --- main ---


def use_fake_detectors(monkeypatch):
    # Never load the real models in tests (slow, and embed needs the embedding model).
    fake_detectors = {
        "plain": make_fake_detector(uses_language=False),
        "lang": make_fake_detector(uses_language=True),
    }
    monkeypatch.setattr(evaluate, "DETECTORS", fake_detectors)
    return fake_detectors


def test_main_on_empty_folder_does_not_crash(tmp_path, monkeypatch, capsys):
    use_fake_detectors(monkeypatch)
    (tmp_path / "de").mkdir()  # exists but empty; "en" does not exist at all

    evaluate.main(["--eval-dir", str(tmp_path)])

    output = capsys.readouterr().out
    assert "does not exist - skipping en" in output
    assert "No videos in" in output
    assert "nothing to report" in output
    assert "fake-v1" in output


def test_main_with_one_video_prints_table_and_ignores_calibration_folder(tmp_path, monkeypatch, capsys):
    fake_detectors = use_fake_detectors(monkeypatch)
    video = {
        "video_id": "abc",
        "language": "de",
        "sponsor_segments": [segment(10, 20)],
        "snippets": [{"text": "hallo", "start": 0.0, "duration": 5.0}],
    }
    (tmp_path / "de").mkdir()
    (tmp_path / "de" / "abc.json").write_text(json.dumps(video))
    (tmp_path / "de_calib").mkdir()
    (tmp_path / "de_calib" / "abc.json").write_text(json.dumps(video))

    evaluate.main(["--eval-dir", str(tmp_path), "--per-video"])

    output = capsys.readouterr().out
    assert "| de | plain | 1 |" in output
    assert "| de | lang | 1 |" in output
    assert "de_calib" not in output
    # Each detector ran exactly once (only the de folder), the language one got "de".
    assert fake_detectors["lang"].calls == ["de"]
    assert fake_detectors["plain"].calls == ["no language"]


# --- English test split ---


class FakeModel:
    """Stands in for a trained model: remembers what it was trained on and asked about."""

    def __init__(self, training_inputs):
        self.training_inputs = list(training_inputs)
        self.predicted_inputs = []

    def predict_proba(self, inputs):
        rows = []
        for one_input in inputs:
            self.predicted_inputs.append(one_input)
            # [probability "no sponsor", probability "sponsor"]: never sponsor.
            rows.append([0.9, 0.1])
        return rows


def write_fake_training_videos(videos_dir, count):
    """Write count videos whose snippet texts name their video, e.g. "video3 part0"."""
    videos_dir.mkdir()
    for video_number in range(count):
        video_id = "video" + str(video_number)
        snippets = []
        for part in range(3):
            snippets.append(
                {"text": video_id + " part" + str(part), "start": part * 5.0, "duration": 5.0, "is_sponsor": False}
            )
        video = {"video_id": video_id, "sponsor_segments": [segment(0, 15)], "snippets": snippets}
        (videos_dir / (video_id + ".json")).write_text(json.dumps(video))


def video_ids_in_texts(texts):
    """Return the set of video ids ("video3") that appear in the snippet window texts."""
    video_ids = set()
    for text in texts:
        for word in text.split():
            if word.startswith("video"):
                video_ids.add(word)
    return video_ids


def use_fake_training(monkeypatch):
    """Replace training and embedding with fakes; return the dict the fakes fill in."""
    trained = {}

    def fake_train_pipeline(texts, labels):
        trained["ml"] = FakeModel(texts)
        return trained["ml"]

    def fake_train_embed_classifier(embeddings, labels):
        trained["embed"] = FakeModel(embeddings)
        return trained["embed"]

    def fake_embed_texts(texts):
        # The "embedding" of a text is the text itself, so the tests can see which texts were used.
        return list(texts)

    monkeypatch.setattr(evaluate.train_model, "train_pipeline", fake_train_pipeline)
    monkeypatch.setattr(evaluate.train_model, "train_embed_classifier", fake_train_embed_classifier)
    monkeypatch.setattr(evaluate.embed_detector, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(evaluate, "shipped_english_embed_threshold", lambda embed_model_path=None: 0.9)
    return trained


def expected_split_ids(videos_dir):
    """The video ids of train_model's train and test part, computed the official way."""
    videos = evaluate.train_model.load_videos(videos_dir)
    train_videos, test_videos = evaluate.train_model.split_videos(videos, 0.2, 42)
    train_ids = set()
    for video in train_videos:
        train_ids.add(video["video_id"])
    test_ids = set()
    for video in test_videos:
        test_ids.add(video["video_id"])
    return train_ids, test_ids


def test_english_test_split_trains_without_test_videos_and_evaluates_only_them(tmp_path, monkeypatch):
    videos_dir = tmp_path / "videos"
    write_fake_training_videos(videos_dir, 10)
    trained = use_fake_training(monkeypatch)
    train_ids, test_ids = expected_split_ids(videos_dir)

    rows = evaluate.evaluate_english_test_split(videos_dir, per_video=False)

    # Both models were trained on exactly the train videos, never on a test video.
    assert video_ids_in_texts(trained["ml"].training_inputs) == train_ids
    assert video_ids_in_texts(trained["embed"].training_inputs) == train_ids
    # The retrained models (not the shipped ones) were asked about exactly the test videos.
    assert video_ids_in_texts(trained["ml"].predicted_inputs) == test_ids
    assert video_ids_in_texts(trained["embed"].predicted_inputs) == test_ids
    # One row per method, labelled as test split, each over all test videos.
    method_names = []
    for language_label, method_name, summary in rows:
        assert language_label == "en (test split)"
        assert summary["videos"] == len(test_ids)
        method_names.append(method_name)
    assert method_names == ["keyword", "ml", "embed", "store"]


def test_english_test_split_restores_the_shipped_models(tmp_path, monkeypatch):
    videos_dir = tmp_path / "videos"
    write_fake_training_videos(videos_dir, 10)
    use_fake_training(monkeypatch)
    monkeypatch.setattr(evaluate.ml_detector, "_loaded_model", "shipped ml")
    monkeypatch.setattr(evaluate.embed_detector, "_loaded_model", "shipped embed")

    evaluate.evaluate_english_test_split(videos_dir, per_video=False)

    assert evaluate.ml_detector._loaded_model == "shipped ml"
    assert evaluate.embed_detector._loaded_model == "shipped embed"


def test_english_test_split_embed_uses_shipped_english_threshold(tmp_path, monkeypatch):
    videos_dir = tmp_path / "videos"
    write_fake_training_videos(videos_dir, 10)
    use_fake_training(monkeypatch)
    seen_models = []

    def recording_detect_segments(snippets, language):
        seen_models.append(evaluate.embed_detector._loaded_model)
        return []

    monkeypatch.setattr(evaluate.embed_detector, "detect_segments", recording_detect_segments)

    evaluate.evaluate_english_test_split(videos_dir, per_video=False)

    assert len(seen_models) > 0
    for model in seen_models:
        assert model["threshold"] == 0.9
        assert "thresholds_by_language" not in model


def test_main_with_english_test_split_prints_labelled_rows(tmp_path, monkeypatch, capsys):
    videos_dir = tmp_path / "videos"
    write_fake_training_videos(videos_dir, 10)
    use_fake_training(monkeypatch)
    _, test_ids = expected_split_ids(videos_dir)
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()

    evaluate.main(["--english-test-split", "--videos-dir", str(videos_dir), "--eval-dir", str(eval_dir)])

    output = capsys.readouterr().out
    assert "| en (test split) | keyword | {} |".format(len(test_ids)) in output
    assert "| en (test split) | ml | {} |".format(len(test_ids)) in output
    assert "| en (test split) | embed | {} |".format(len(test_ids)) in output


# --- folders other than the language code, external videos, older model files ---


def test_language_of_folder():
    assert evaluate.language_of_folder("de_ext") == "de"
    assert evaluate.language_of_folder("en") == "en"


def test_main_eval_folder_de_ext_runs_with_language_de_and_skips_calibration(tmp_path, monkeypatch, capsys):
    fake_detectors = use_fake_detectors(monkeypatch)
    video = {"video_id": "abc", "sponsor_segments": [segment(10, 20)], "snippets": []}
    for folder_name in ["de_ext", "de_calib"]:
        (tmp_path / folder_name).mkdir()
        (tmp_path / folder_name / "abc.json").write_text(json.dumps(video))

    evaluate.main(["--eval-dir", str(tmp_path), "--eval-folders", "de_ext", "de_calib"])

    output = capsys.readouterr().out
    assert "| de_ext | lang | 1 |" in output
    assert "Skipping de_calib" in output
    # Only de_ext was scored, with the language code "de" (embed picks its threshold by it).
    assert fake_detectors["lang"].calls == ["de"]


def write_external_videos(folder, video_ids):
    folder.mkdir()
    for video_id in video_ids:
        snippets = [{"text": video_id + " part0", "start": 0.0, "duration": 5.0, "is_sponsor": False}]
        video = {"video_id": video_id, "sponsor_segments": [], "snippets": snippets}
        (folder / (video_id + ".json")).write_text(json.dumps(video))


def test_english_test_split_with_external_videos_trains_on_them_but_never_tests_on_them(tmp_path, monkeypatch):
    videos_dir = tmp_path / "videos"
    write_fake_training_videos(videos_dir, 10)
    write_external_videos(tmp_path / "external", ["videoX1", "videoX2"])
    trained = use_fake_training(monkeypatch)
    train_ids, test_ids = expected_split_ids(videos_dir)
    external_videos = evaluate.train_model.load_videos(tmp_path / "external")

    evaluate.evaluate_english_test_split(videos_dir, False, external_videos, tmp_path / "no_eval_dir")

    expected_training_ids = train_ids | {"videoX1", "videoX2"}
    assert video_ids_in_texts(trained["ml"].training_inputs) == expected_training_ids
    assert video_ids_in_texts(trained["embed"].training_inputs) == expected_training_ids
    assert video_ids_in_texts(trained["ml"].predicted_inputs) == test_ids


def test_english_test_split_stops_when_an_external_video_is_an_eval_video(tmp_path, monkeypatch):
    videos_dir = tmp_path / "videos"
    write_fake_training_videos(videos_dir, 10)
    trained = use_fake_training(monkeypatch)
    write_external_videos(tmp_path / "external", ["videoX1"])
    eval_dir = tmp_path / "eval"
    (eval_dir / "de_ext").mkdir(parents=True)
    (eval_dir / "de_ext" / "video_ids.txt").write_text("videoX1\n")
    external_videos = evaluate.train_model.load_videos(tmp_path / "external")

    # pytest.raises: the test passes only if the code inside raises this error.
    with pytest.raises(ValueError):
        evaluate.evaluate_english_test_split(videos_dir, False, external_videos, eval_dir)
    assert trained == {}


def test_main_uses_given_model_file_and_restores_the_loaded_one(tmp_path, monkeypatch):
    seen_models = []

    def recording_detect_segments(snippets, language):
        seen_models.append(evaluate.embed_detector._loaded_model)
        return []

    fake_detector = types.SimpleNamespace(
        METHOD_NAME="embed-v9", USES_LANGUAGE=True, detect_segments=recording_detect_segments
    )
    monkeypatch.setattr(evaluate, "DETECTORS", {"embed": fake_detector})
    monkeypatch.setattr(evaluate.embed_detector, "_loaded_model", "current model")
    model_file = tmp_path / "embed-v3.joblib"
    evaluate.joblib.dump({"threshold": 0.9, "name": "old"}, model_file)
    (tmp_path / "de").mkdir()
    video = {"video_id": "abc", "sponsor_segments": [], "snippets": []}
    (tmp_path / "de" / "abc.json").write_text(json.dumps(video))

    evaluate.main(["--eval-dir", str(tmp_path), "--embed-model", str(model_file)])

    assert seen_models == [{"threshold": 0.9, "name": "old"}]
    assert evaluate.embed_detector._loaded_model == "current model"


def test_signed_boundary_errors_negative_means_too_early():
    true_segments = [{"start": 108.0, "end": 185.0}]
    # Like 1RsKsEpUH3c: one detection starts far too early and stops right after the announcement.
    detected = [{"start": 51.0, "end": 113.0}, {"start": 139.0, "end": 206.0}]
    start_errors, end_errors = evaluate.signed_boundary_errors(detected, true_segments)
    assert start_errors == [-57.0, 31.0]
    assert end_errors == [-72.0, 21.0]


def test_count_detections_outside_uses_nearest_true_segment():
    true_segments = [{"start": 100.0, "end": 150.0}, {"start": 500.0, "end": 550.0}]
    detected = [
        {"start": 60.0, "end": 95.0},  # completely before the first ad
        {"start": 120.0, "end": 140.0},  # overlaps: not counted
        {"start": 160.0, "end": 170.0},  # completely after the first ad (nearest)
        {"start": 480.0, "end": 490.0},  # completely before the second ad (nearest)
    ]
    assert evaluate.count_detections_outside(detected, true_segments) == (2, 1)
    assert evaluate.count_detections_outside(detected, []) == (0, 0)


def test_summarize_reports_boundary_errors_and_outside_shares():
    true_segments = [{"start": 100.0, "end": 150.0}]
    results = [
        evaluate.evaluate_video([{"start": 90.0, "end": 155.0}, {"start": 20.0, "end": 40.0}], true_segments),
        evaluate.evaluate_video([{"start": 110.0, "end": 145.0}], true_segments),
        # Ad-free video: its detection must not count in the before/after shares.
        evaluate.evaluate_video([{"start": 10.0, "end": 30.0}], []),
    ]
    summary = evaluate.summarize(results)
    assert summary["matched_detections"] == 2
    assert summary["mean_start_error_seconds"] == 0.0
    assert summary["mean_end_error_seconds"] == 0.0
    assert summary["p90_end_error_seconds"] == pytest.approx(4.0)
    assert summary["p10_start_error_seconds"] == pytest.approx(-8.0)
    assert summary["detected_segments_in_ad_videos"] == 3
    assert summary["share_completely_before"] == pytest.approx(1 / 3)
    assert summary["share_completely_after"] == 0.0
    table = evaluate.format_boundary_table([("en", "ml", summary)])
    assert "| en | ml | 2 |" in table


def test_store_detector_uses_ml_for_english_and_de_ml_for_german_and_keyword_otherwise(monkeypatch):
    import store_detector

    monkeypatch.setattr(
        store_detector.ml_detector, "detect_segments", lambda snippets, chapters=None, video_duration=None: [{"start": 1.0, "end": 2.0}]
    )
    monkeypatch.setattr(store_detector.ml_detector, "de_model_is_available", lambda: True)
    monkeypatch.setattr(
        store_detector.ml_detector, "detect_de_segments", lambda snippets, chapters=None, video_duration=None: [{"start": 3.0, "end": 4.0}]
    )
    monkeypatch.setattr(
        store_detector.keyword_detector, "detect_segments", lambda snippets, chapters=None, video_duration=None: [{"start": 5.0, "end": 9.0}]
    )
    assert store_detector.detect_segments([], "en") == [{"start": 1.0, "end": 2.0}]
    assert store_detector.detect_segments([], "de") == [{"start": 3.0, "end": 4.0}]
    assert store_detector.detect_segments([], "fr") == [{"start": 5.0, "end": 9.0}]


def test_live_split_is_deterministic_and_keeps_inspected_videos_in_calibration(tmp_path):
    live_dir = tmp_path / "live"
    live_dir.mkdir()
    ids = ["1RsKsEpUH3c", "XPct6sCkkpU", "aaaaaaaaaaa", "bbbbbbbbbbb", "ccccccccccc", "ddddddddddd"]
    for video_id in ids:
        (live_dir / (video_id + ".json")).write_text(
            json.dumps({"video_id": video_id, "language": "en", "snippets": [], "sponsor_segments": []})
        )
    calibration = {video["video_id"] for video in evaluate.load_live_videos(tmp_path, "calib")}
    test = {video["video_id"] for video in evaluate.load_live_videos(tmp_path, "test")}
    assert {"1RsKsEpUH3c", "XPct6sCkkpU"} <= calibration
    assert calibration.isdisjoint(test)
    assert calibration | test == set(ids)
    assert len(evaluate.load_live_videos(tmp_path, "all")) == len(ids)
