import random

import collect_dataset


def make_raw_segment(start, end, category="sponsor", action_type="skip", votes=0):
    # Same shape as one entry of SponsorBlock's "segments" list (only the fields we use).
    return {
        "category": category,
        "actionType": action_type,
        "votes": votes,
        "segment": [start, end],
    }


def test_filter_keeps_sponsor_skip_segments():
    raw_segments = [make_raw_segment(10.0, 50.0)]

    assert collect_dataset.filter_sponsor_segments(raw_segments) == [{"start": 10.0, "end": 50.0}]


def test_filter_drops_other_categories_actions_and_downvoted():
    raw_segments = [
        make_raw_segment(0.0, 5.0, category="selfpromo"),
        make_raw_segment(5.0, 10.0, action_type="mute"),
        make_raw_segment(10.0, 20.0, votes=-1),
    ]

    assert collect_dataset.filter_sponsor_segments(raw_segments) == []


def test_filter_drops_segments_shorter_than_minimum():
    raw_segments = [
        make_raw_segment(39.5, 44.1),  # 4.6 s, like the intro-music case we found
        make_raw_segment(100.0, 110.0),  # exactly 10 s is kept
    ]

    assert collect_dataset.filter_sponsor_segments(raw_segments) == [{"start": 100.0, "end": 110.0}]


def test_snippet_with_middle_inside_segment_is_sponsor():
    snippets = [{"text": "use code SKIP", "start": 12.0, "duration": 4.0}]
    segments = [{"start": 10.0, "end": 50.0}]

    labelled = collect_dataset.label_snippets(snippets, segments)

    assert labelled[0]["is_sponsor"] is True


def test_snippet_only_touching_segment_start_is_not_sponsor():
    # Snippet runs 7–11 s, middle at 9 s: before the segment starts at 10 s.
    snippets = [{"text": "and now", "start": 7.0, "duration": 4.0}]
    segments = [{"start": 10.0, "end": 50.0}]

    labelled = collect_dataset.label_snippets(snippets, segments)

    assert labelled[0]["is_sponsor"] is False


def test_snippet_with_middle_exactly_at_segment_end_is_not_sponsor():
    # Middle at 50 s, segment ends at 50 s: the end is exclusive.
    snippets = [{"text": "back to the video", "start": 48.0, "duration": 4.0}]
    segments = [{"start": 10.0, "end": 50.0}]

    labelled = collect_dataset.label_snippets(snippets, segments)

    assert labelled[0]["is_sponsor"] is False


def test_label_snippets_does_not_change_input():
    snippets = [{"text": "hello", "start": 0.0, "duration": 2.0}]

    collect_dataset.label_snippets(snippets, [])

    assert "is_sponsor" not in snippets[0]


def test_random_hash_prefix_is_four_hex_characters_and_reproducible():
    first = collect_dataset.random_hash_prefix(random.Random(1))
    second = collect_dataset.random_hash_prefix(random.Random(1))

    assert len(first) == 4
    assert int(first, 16) >= 0
    assert first == second


def test_load_env_file_reads_keys_and_ignores_comments(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("# a comment\n\n YOUTUBE_API_KEY = abc123 \nOTHER=x=y\n")

    values = collect_dataset.load_env_file(env_file)

    assert values == {"YOUTUBE_API_KEY": "abc123", "OTHER": "x=y"}


def test_load_env_file_missing_file_gives_empty_dict(tmp_path):
    assert collect_dataset.load_env_file(tmp_path / "missing.env") == {}


def test_api_key_from_environment_wins_over_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("YOUTUBE_API_KEY=from_file\n")
    monkeypatch.setattr(collect_dataset, "ENV_FILE", env_file)
    monkeypatch.setenv("YOUTUBE_API_KEY", "from_terminal")

    assert collect_dataset.get_youtube_api_key() == "from_terminal"


def test_api_key_from_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("YOUTUBE_API_KEY=from_file\n")
    monkeypatch.setattr(collect_dataset, "ENV_FILE", env_file)
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)

    assert collect_dataset.get_youtube_api_key() == "from_file"


def test_no_api_key_gives_none(tmp_path, monkeypatch):
    # An empty value, as in .env.example, counts as "no key".
    env_file = tmp_path / ".env"
    env_file.write_text("YOUTUBE_API_KEY=\n")
    monkeypatch.setattr(collect_dataset, "ENV_FILE", env_file)
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)

    assert collect_dataset.get_youtube_api_key() is None


def test_classify_language_for_english():
    assert collect_dataset.classify_language("en", "en") == "match"
    assert collect_dataset.classify_language("en-US", "en") == "match"
    assert collect_dataset.classify_language("en-GB", "en") == "match"
    assert collect_dataset.classify_language("de", "en") == "other"
    assert collect_dataset.classify_language("es", "en") == "other"
    assert collect_dataset.classify_language(None, "en") == "unknown"
    assert collect_dataset.classify_language("", "en") == "unknown"


def test_classify_language_for_german():
    assert collect_dataset.classify_language("de", "de") == "match"
    assert collect_dataset.classify_language("de-AT", "de") == "match"
    assert collect_dataset.classify_language("en", "de") == "other"
    # Must not match just because the code starts with the same letter.
    assert collect_dataset.classify_language("da", "de") == "other"


def test_split_into_batches():
    items = list(range(120))

    batches = collect_dataset.split_into_batches(items, 50)

    assert len(batches) == 3
    assert len(batches[0]) == 50
    assert len(batches[2]) == 20
    assert collect_dataset.split_into_batches([], 50) == []


def fake_fetch_video_languages_mixed(video_ids, api_key):
    # "gone" is missing on purpose, like a deleted or private video.
    return {"english": "en-US", "silent": None, "german": "de"}


def test_filter_by_language_keeps_english_and_unknown(monkeypatch):
    monkeypatch.setattr(collect_dataset, "fetch_video_languages", fake_fetch_video_languages_mixed)

    kept, skipped, counts = collect_dataset.filter_by_language(["english", "silent", "german", "gone"], "key", "en")

    assert kept == ["english", "silent"]
    assert skipped == [("german", "other:de"), ("gone", "not-found")]
    assert counts == {"match": 1, "unknown": 1, "other": 1, "not found": 1}


def test_filter_by_language_for_german_drops_unknown_without_remembering(monkeypatch):
    monkeypatch.setattr(collect_dataset, "fetch_video_languages", fake_fetch_video_languages_mixed)

    kept, skipped, counts = collect_dataset.filter_by_language(["english", "silent", "german", "gone"], "key", "de")

    assert kept == ["german"]
    # "silent" is neither kept nor in the skip list: the next run checks it again.
    assert skipped == [("english", "other:en-US"), ("gone", "not-found")]
    assert counts == {"match": 1, "unknown": 1, "other": 1, "not found": 1}


SKIP_FILE_LINES = (
    "bare\n"  # format from before reasons existed (English runs)
    "gone not-found\n"
    "german other:de\n"
    "french other:fr\n"
    "\n"
    "oldtranscript transcript:NoTranscriptFound\n"  # format without language (English runs)
    "noen transcript-en:NoTranscriptFound\n"
    "node transcript-de:NoTranscriptFound\n"
)


def test_read_skipped_ids_for_english(tmp_path):
    skip_file = tmp_path / "skipped.txt"
    skip_file.write_text(SKIP_FILE_LINES)

    assert collect_dataset.read_skipped_ids(skip_file, "en") == {
        "bare", "gone", "german", "french", "oldtranscript", "noen",
    }


def test_read_skipped_ids_for_german_brings_back_german_and_old_english_skips(tmp_path):
    skip_file = tmp_path / "skipped.txt"
    skip_file.write_text(SKIP_FILE_LINES)

    # Candidates again: "german" (other:de), "bare", "oldtranscript" and "noen"
    # (they only had no ENGLISH transcript).
    assert collect_dataset.read_skipped_ids(skip_file, "de") == {"gone", "french", "node"}


def test_read_skipped_ids_one_applying_line_is_enough(tmp_path):
    skip_file = tmp_path / "skipped.txt"
    # First rejected by an English run, then by a German run.
    skip_file.write_text("abc other:de\nabc transcript-de:NoTranscriptFound\n")

    assert collect_dataset.read_skipped_ids(skip_file, "de") == {"abc"}


def test_read_skipped_ids_missing_file_gives_empty_set(tmp_path):
    assert collect_dataset.read_skipped_ids(tmp_path / "missing.txt", "en") == set()


def test_all_saved_ids_cover_training_and_every_eval_folder(tmp_path, monkeypatch):
    videos_dir = tmp_path / "videos"
    eval_dir = tmp_path / "eval"
    for folder in [videos_dir, eval_dir / "en", eval_dir / "de"]:
        folder.mkdir(parents=True)
    (videos_dir / "train1.json").write_text("{}")
    (eval_dir / "en" / "evalen.json").write_text("{}")
    (eval_dir / "de" / "evalde.json").write_text("{}")
    monkeypatch.setattr(collect_dataset, "VIDEOS_DIR", videos_dir)
    monkeypatch.setattr(collect_dataset, "EVAL_DIR", eval_dir)

    assert collect_dataset.all_saved_video_ids() == {"train1", "evalen", "evalde"}


def test_video_ids_file_stays_in_place_for_training_and_moves_for_eval(tmp_path, monkeypatch):
    videos_dir = tmp_path / "videos"
    monkeypatch.setattr(collect_dataset, "VIDEOS_DIR", videos_dir)
    monkeypatch.setattr(collect_dataset, "VIDEO_IDS_FILE", tmp_path / "video_ids.txt")

    assert collect_dataset.video_ids_file_for(videos_dir) == tmp_path / "video_ids.txt"
    assert collect_dataset.video_ids_file_for(tmp_path / "eval" / "de") == tmp_path / "eval" / "de" / "video_ids.txt"


def test_remember_skipped_video_appends_id_and_reason(tmp_path, monkeypatch):
    skip_file = tmp_path / "skipped.txt"
    monkeypatch.setattr(collect_dataset, "SKIPPED_IDS_FILE", skip_file)

    collect_dataset.remember_skipped_video("abc123", "other:de")
    collect_dataset.remember_skipped_video("xyz789", "not-found")

    assert skip_file.read_text() == "abc123 other:de\nxyz789 not-found\n"


def test_filter_by_language_asks_in_batches_of_50(monkeypatch):
    calls = []

    def fake_fetch_video_languages(video_ids, api_key):
        calls.append(len(video_ids))
        languages = {}
        for video_id in video_ids:
            languages[video_id] = "en"
        return languages

    monkeypatch.setattr(collect_dataset, "fetch_video_languages", fake_fetch_video_languages)
    video_ids = []
    for number in range(120):
        video_ids.append("video" + str(number))

    kept, skipped, counts = collect_dataset.filter_by_language(video_ids, "key", "en")

    assert calls == [50, 50, 20]
    assert len(kept) == 120


def make_video_files(folder, video_ids):
    folder.mkdir(parents=True, exist_ok=True)
    for video_id in video_ids:
        (folder / (video_id + ".json")).write_text("{}")


def use_tmp_data_folders(tmp_path, monkeypatch):
    videos_dir = tmp_path / "videos"
    eval_dir = tmp_path / "eval"
    monkeypatch.setattr(collect_dataset, "VIDEOS_DIR", videos_dir)
    monkeypatch.setattr(collect_dataset, "EVAL_DIR", eval_dir)
    return videos_dir, eval_dir


def test_no_videos_in_several_folders_gives_empty_list(tmp_path, monkeypatch):
    videos_dir, eval_dir = use_tmp_data_folders(tmp_path, monkeypatch)
    make_video_files(videos_dir, ["train1", "train2"])
    make_video_files(eval_dir / "de", ["de1"])
    make_video_files(eval_dir / "de_calib", ["calib1"])

    assert collect_dataset.find_videos_in_several_folders() == []


def test_video_in_training_and_eval_folder_is_reported(tmp_path, monkeypatch):
    videos_dir, eval_dir = use_tmp_data_folders(tmp_path, monkeypatch)
    make_video_files(videos_dir, ["train1", "shared"])
    make_video_files(eval_dir / "de", ["de1", "shared"])

    assert collect_dataset.find_videos_in_several_folders() == [("shared", ["videos", "eval/de"])]


def test_video_in_two_eval_folders_is_reported(tmp_path, monkeypatch):
    videos_dir, eval_dir = use_tmp_data_folders(tmp_path, monkeypatch)
    make_video_files(videos_dir, ["train1"])
    make_video_files(eval_dir / "de", ["de1", "shared"])
    make_video_files(eval_dir / "de_calib", ["calib1", "shared"])

    assert collect_dataset.find_videos_in_several_folders() == [("shared", ["eval/de", "eval/de_calib"])]


def test_missing_folders_give_empty_list(tmp_path, monkeypatch):
    use_tmp_data_folders(tmp_path, monkeypatch)

    assert collect_dataset.find_videos_in_several_folders() == []


def test_collect_stops_before_network_when_folders_overlap(tmp_path, monkeypatch):
    videos_dir, eval_dir = use_tmp_data_folders(tmp_path, monkeypatch)
    make_video_files(videos_dir, ["shared"])
    make_video_files(eval_dir / "de", ["shared"])

    def fail_if_called(hash_prefix):
        raise AssertionError("collect() must not contact SponsorBlock when folders overlap")

    monkeypatch.setattr(collect_dataset, "fetch_sponsorblock_videos", fail_if_called)

    collect_dataset.collect(5, 42, 0, "en", eval_dir / "en")

    # Stopped before creating the output folder.
    assert not (eval_dir / "en").exists()
