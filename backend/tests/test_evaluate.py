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
