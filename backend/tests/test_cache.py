import cache

# "tmp_path" is a pytest fixture: pytest passes in a fresh temporary folder
# for each test, so tests never touch the real cache.sqlite3.


def test_unknown_video_returns_none(tmp_path):
    db_path = tmp_path / "test.sqlite3"

    assert cache.get_cached_segments("abc", "keyword-v1", db_path) is None


def test_save_and_read_back(tmp_path):
    db_path = tmp_path / "test.sqlite3"
    segments = [{"start": 10.0, "end": 24.0}]

    cache.save_segments("abc", "keyword-v1", segments, db_path)

    assert cache.get_cached_segments("abc", "keyword-v1", db_path) == segments


def test_empty_result_is_cached_as_empty_list(tmp_path):
    db_path = tmp_path / "test.sqlite3"

    cache.save_segments("abc", "keyword-v1", [], db_path)

    # [] (cached, nothing found) must be distinguishable from None (not cached).
    assert cache.get_cached_segments("abc", "keyword-v1", db_path) == []


def test_other_method_version_is_a_cache_miss(tmp_path):
    db_path = tmp_path / "test.sqlite3"
    cache.save_segments("abc", "keyword-v1", [{"start": 1.0, "end": 2.0}], db_path)

    assert cache.get_cached_segments("abc", "keyword-v2", db_path) is None


def test_saving_again_overwrites(tmp_path):
    db_path = tmp_path / "test.sqlite3"
    cache.save_segments("abc", "keyword-v1", [{"start": 1.0, "end": 2.0}], db_path)
    cache.save_segments("abc", "keyword-v1", [{"start": 5.0, "end": 6.0}], db_path)

    assert cache.get_cached_segments("abc", "keyword-v1", db_path) == [{"start": 5.0, "end": 6.0}]


def test_unknown_video_has_no_cached_language(tmp_path):
    db_path = tmp_path / "test.sqlite3"

    assert cache.get_cached_language("abc", db_path) is None


def test_save_and_read_back_language(tmp_path):
    db_path = tmp_path / "test.sqlite3"

    cache.save_language("abc", "de", db_path)

    assert cache.get_cached_language("abc", db_path) == "de"
