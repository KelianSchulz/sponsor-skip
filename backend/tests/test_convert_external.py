import json

import convert_external


def write_video(folder, video_id):
    folder.mkdir(parents=True, exist_ok=True)
    video = {"video_id": video_id, "language": "en", "sponsor_segments": [], "snippets": []}
    (folder / (video_id + ".json")).write_text(json.dumps(video))


def test_excluded_ids_cover_training_videos_and_all_eval_sets(tmp_path):
    for index in range(5):
        write_video(tmp_path / "videos", "train" + str(index))
    write_video(tmp_path / "eval" / "de", "germantest")
    write_video(tmp_path / "eval" / "de_calib", "germancalib")
    # An eval ID that is only listed in video_ids.txt (JSON not downloaded) counts too.
    (tmp_path / "eval" / "en").mkdir(parents=True)
    (tmp_path / "eval" / "en" / "video_ids.txt").write_text("onlylisted\n")

    excluded = convert_external.excluded_video_ids(tmp_path)

    for index in range(5):
        assert "train" + str(index) in excluded
    assert "germantest" in excluded
    assert "germancalib" in excluded
    assert "onlylisted" in excluded


def test_remove_excluded_videos_drops_overlaps():
    videos = [{"video_id": "keep"}, {"video_id": "eval1"}]

    kept, removed_count = convert_external.remove_excluded_videos(videos, {"eval1"})

    assert kept == [{"video_id": "keep"}]
    assert removed_count == 1


def test_captions_to_snippets_removes_rolling_repeats():
    cues = [
        {"start": 3.4, "end": 3.41, "text": "hello there"},
        {"start": 3.41, "end": 6.7, "text": "hello there\nthis video is"},
        {"start": 6.7, "end": 6.71, "text": "this video is"},
        {"start": 6.71, "end": 9.0, "text": "this video is\nsponsored by"},
    ]

    snippets = convert_external.captions_to_snippets(cues)

    texts = []
    for snippet in snippets:
        texts.append(snippet["text"])
    assert texts == ["hello there", "this video is", "sponsored by"]
    assert snippets[0]["start"] == 3.4
    assert abs(snippets[0]["duration"] - 0.01) < 1e-9
    assert snippets[2]["start"] == 6.71


def test_base_language_rejects_translated_tracks():
    assert convert_external.base_language("en-US") == "en"
    assert convert_external.base_language("de") == "de"
    assert convert_external.base_language("en-ehkg1hFWq8A") is None
