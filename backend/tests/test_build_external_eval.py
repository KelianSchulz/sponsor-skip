import json

import pytest

import build_external_eval


def write_video(folder, video_id):
    folder.mkdir(parents=True, exist_ok=True)
    video = {"video_id": video_id, "language": "de", "sponsor_segments": [], "snippets": []}
    (folder / (video_id + ".json")).write_text(json.dumps(video))


def test_assign_pool_is_deterministic_and_disjoint():
    pool_ids = set()
    for index in range(30):
        pool_ids.add("video" + str(index))

    calib_ids, test_ids = build_external_eval.assign_pool(pool_ids, 8, seed=1)
    calib_again, test_again = build_external_eval.assign_pool(set(sorted(pool_ids, reverse=True)), 8, seed=1)

    assert len(calib_ids) == 8
    assert len(test_ids) == 22
    assert set(calib_ids) & set(test_ids) == set()
    assert calib_ids == calib_again
    assert test_ids == test_again


def test_assign_pool_with_negative_calib_count_puts_all_in_test():
    calib_ids, test_ids = build_external_eval.assign_pool({"a", "b"}, -3, seed=1)

    assert calib_ids == []
    assert test_ids == ["a", "b"]


def test_build_fills_calib_up_to_total_and_moves_the_rest(tmp_path):
    write_video(tmp_path / "eval" / "de_calib", "oldcalib")
    (tmp_path / "eval" / "de_calib" / "video_ids.txt").write_text("oldcalib\n")
    for index in range(6):
        write_video(tmp_path / "external" / "videos_de", "pool" + str(index))

    build_external_eval.build(tmp_path, "de", calib_total=3, seed=1)

    calib_ids = (tmp_path / "eval" / "de_calib" / "video_ids.txt").read_text().split()
    test_ids = (tmp_path / "eval" / "de_ext" / "video_ids.txt").read_text().split()
    assert len(calib_ids) == 3
    assert "oldcalib" in calib_ids
    assert len(test_ids) == 4
    # Moved, not copied: the pool is empty afterwards.
    assert list((tmp_path / "external" / "videos_de").glob("*.json")) == []


def test_build_refuses_pool_video_that_is_already_in_eval(tmp_path):
    write_video(tmp_path / "eval" / "de", "dup")
    write_video(tmp_path / "external" / "videos_de", "dup")

    with pytest.raises(ValueError):
        build_external_eval.build(tmp_path, "de", calib_total=3, seed=1)
