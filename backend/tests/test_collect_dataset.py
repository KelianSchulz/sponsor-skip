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


def test_classify_language():
    assert collect_dataset.classify_language("en") == "english"
    assert collect_dataset.classify_language("en-US") == "english"
    assert collect_dataset.classify_language("en-GB") == "english"
    assert collect_dataset.classify_language("de") == "other"
    assert collect_dataset.classify_language("es") == "other"
    assert collect_dataset.classify_language(None) == "unknown"
    assert collect_dataset.classify_language("") == "unknown"


def test_split_into_batches():
    items = list(range(120))

    batches = collect_dataset.split_into_batches(items, 50)

    assert len(batches) == 3
    assert len(batches[0]) == 50
    assert len(batches[2]) == 20
    assert collect_dataset.split_into_batches([], 50) == []


def test_filter_by_language_keeps_english_and_unknown(monkeypatch):
    def fake_fetch_video_languages(video_ids, api_key):
        # "gone" is missing on purpose, like a deleted or private video.
        return {"english": "en-US", "silent": None, "german": "de"}

    monkeypatch.setattr(collect_dataset, "fetch_video_languages", fake_fetch_video_languages)

    kept, skipped, counts = collect_dataset.filter_by_language(["english", "silent", "german", "gone"], "key")

    assert kept == ["english", "silent"]
    assert skipped == [("german", "other:de"), ("gone", "not-found")]
    assert counts == {"english": 1, "unknown": 1, "other": 1, "not found": 1}


def test_read_skipped_ids_accepts_lines_with_and_without_reason(tmp_path):
    skip_file = tmp_path / "skipped.txt"
    # "old1" is the format from before reasons existed and must stay valid.
    skip_file.write_text("old1\nnew1 other:de\n\nnew2 transcript:NoTranscriptFound\n")

    assert collect_dataset.read_skipped_ids(skip_file) == {"old1", "new1", "new2"}


def test_read_skipped_ids_missing_file_gives_empty_set(tmp_path):
    assert collect_dataset.read_skipped_ids(tmp_path / "missing.txt") == set()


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

    kept, skipped, counts = collect_dataset.filter_by_language(video_ids, "key")

    assert calls == [50, 50, 20]
    assert len(kept) == 120
