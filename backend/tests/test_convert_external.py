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


def test_excluded_ids_cover_external_folders_except_the_ignored_one(tmp_path):
    write_video(tmp_path / "external" / "videos_en", "englishexternal")
    write_video(tmp_path / "external" / "videos_de", "germanpool")

    excluded = convert_external.excluded_video_ids(tmp_path)
    excluded_without_pool = convert_external.excluded_video_ids(
        tmp_path, ignored_folder=tmp_path / "external" / "videos_de"
    )

    assert "englishexternal" in excluded
    assert "germanpool" in excluded
    assert "englishexternal" in excluded_without_pool
    assert "germanpool" not in excluded_without_pool


def test_is_candidate_needs_original_language_and_no_exclusion():
    original_languages = {"german": "de", "englishvideo": "en", "excluded": "de"}

    assert convert_external.is_candidate("german", "de-DE", "de", original_languages, set())
    # German captions of an English video are a translation.
    assert not convert_external.is_candidate("englishvideo", "de", "de", original_languages, set())
    # Auto-translated track.
    assert not convert_external.is_candidate("german", "de-xyz123abc", "de", original_languages, set())
    assert not convert_external.is_candidate("excluded", "de", "de", original_languages, {"excluded"})
    # Unknown in the metadata: not trusted.
    assert not convert_external.is_candidate("unknown", "de", "de", original_languages, set())


def test_guess_language_from_title():
    assert convert_external.guess_language_from_title("Der einfachste Homeserver") == "de"
    assert convert_external.guess_language_from_title("Wie endet das Universum?") == "de"
    assert convert_external.guess_language_from_title("Größter COD-Leak") == "de"
    assert convert_external.guess_language_from_title("How to fix the BEST bike") == "en"
    # No hint or a tie: unknown, so the video is not used.
    assert convert_external.guess_language_from_title("MEME HUNTERS") is None
    assert convert_external.guess_language_from_title("die the") is None
    assert convert_external.guess_language_from_title(None) is None


def test_read_id_list_ignores_empty_lines_and_missing_file(tmp_path):
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("a\n\n b \n")

    assert convert_external.read_id_list(ids_file) == {"a", "b"}
    assert convert_external.read_id_list(tmp_path / "missing.txt") == set()
