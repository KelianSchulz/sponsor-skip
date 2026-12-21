import json

import pytest

import check_splits
import train_model


def write_video(folder, video_id, channel_id=None, channel=None):
    folder.mkdir(parents=True, exist_ok=True)
    video = {"video_id": video_id, "language": "en", "sponsor_segments": [], "snippets": []}
    if channel_id is not None:
        video["channel_id"] = channel_id
    if channel is not None:
        video["channel"] = channel
    (folder / (video_id + ".json")).write_text(json.dumps(video))


def build_clean_data(data_dir):
    for index in range(10):
        write_video(data_dir / "videos", "train" + str(index))
    write_video(data_dir / "external" / "videos_en", "external1")
    write_video(data_dir / "eval" / "de", "germantest")
    write_video(data_dir / "eval" / "de_ext", "germanext")
    write_video(data_dir / "eval" / "de_calib", "germancalib")


def test_clean_data_passes_and_assigns_roles(tmp_path):
    build_clean_data(tmp_path)

    folders = check_splits.check_splits(tmp_path)

    assert folders["eval/de_calib"][0] == "calibration"
    assert folders["eval/de_ext"][0] == "test"
    assert folders["external/videos_en"][0] == "training"
    # The English test split comes out of data/videos, not on top of it.
    train_role, train_ids = folders["videos (train split)"]
    test_role, test_ids = folders["videos (English test split)"]
    assert train_role == "training"
    assert test_role == "test"
    assert len(train_ids) + len(test_ids) == 10
    assert len(train_ids & test_ids) == 0


def test_english_test_split_matches_train_model(tmp_path):
    build_clean_data(tmp_path)
    videos = train_model.load_videos(tmp_path / "videos")
    _, test_videos = train_model.split_videos(videos, train_model.TEST_FRACTION, train_model.SPLIT_SEED)
    expected_ids = set()
    for video in test_videos:
        expected_ids.add(video["video_id"])

    folders = check_splits.check_splits(tmp_path)

    assert folders["videos (English test split)"][1] == expected_ids


def test_calibration_video_also_in_test_set_fails(tmp_path):
    build_clean_data(tmp_path)
    write_video(tmp_path / "eval" / "de_ext", "germancalib")

    with pytest.raises(check_splits.SplitOverlapError) as error:
        check_splits.check_splits(tmp_path)

    assert "germancalib" in str(error.value)


def test_external_training_video_in_eval_fails(tmp_path):
    build_clean_data(tmp_path)
    # Only listed in video_ids.txt (JSON not downloaded): still counts.
    (tmp_path / "eval" / "de" / "video_ids.txt").write_text("germantest\nexternal1\n")

    with pytest.raises(check_splits.SplitOverlapError):
        check_splits.check_splits(tmp_path)


def test_same_video_in_two_test_folders_fails(tmp_path):
    build_clean_data(tmp_path)
    write_video(tmp_path / "eval" / "de_ext", "germantest")

    overlaps = check_splits.find_overlaps(check_splits.ids_by_folder(tmp_path))

    assert overlaps == [("germantest", ["eval/de (test)", "eval/de_ext (test)"])]


def test_browser_train_folders_are_training_and_disjoint_from_live_test(tmp_path):
    build_clean_data(tmp_path)
    write_video(tmp_path / "browser_train" / "de", "browser_de_1")
    write_video(tmp_path / "browser_train" / "en", "browser_en_1")
    write_video(tmp_path / "eval" / "live_calib", "live_calib_1")
    write_video(tmp_path / "eval" / "live_test", "live_test_1")

    folders = check_splits.check_splits(tmp_path)
    assert folders["browser_train/de"][0] == "training"
    assert folders["browser_train/en"][0] == "training"
    assert folders["eval/live_calib"][0] == "calibration"
    assert folders["eval/live_test"][0] == "test"

    # Overlap between browser_train/de and eval/live_test must fail.
    write_video(tmp_path / "browser_train" / "de", "live_test_1")
    with pytest.raises(check_splits.SplitOverlapError) as error:
        check_splits.check_splits(tmp_path)
    assert "live_test_1" in str(error.value)


def test_live_test_en2_is_test_and_checks_video_and_channel_disjointness(tmp_path):
    build_clean_data(tmp_path)
    write_video(tmp_path / "browser_train" / "en", "browser_en_1", channel_id="UC_TRAIN_1", channel="Train Channel")
    write_video(tmp_path / "eval" / "live_test", "live_test_1", channel_id="UC_OLD_TEST", channel="Old Test Channel")
    write_video(tmp_path / "eval" / "live_test_en2", "en2_vid_1", channel_id="UC_FRESH_EN2", channel="Fresh Channel")

    folders = check_splits.check_splits(tmp_path)
    assert folders["eval/live_test_en2"][0] == "test"
    assert folders["eval/live_test_en2"][1] == {"en2_vid_1"}

    # Video ID overlap with live_test_en2 must fail.
    write_video(tmp_path / "eval" / "live_test_en2", "live_test_1", channel_id="UC_OTHER", channel="Other")
    with pytest.raises(check_splits.SplitOverlapError) as error:
        check_splits.check_splits(tmp_path)
    assert "live_test_1" in str(error.value)
    (tmp_path / "eval" / "live_test_en2" / "live_test_1.json").unlink()

    # Channel ID overlap between live_test_en2 and browser_train/en must fail.
    write_video(tmp_path / "eval" / "live_test_en2", "en2_vid_2", channel_id="UC_TRAIN_1", channel="Different Name")
    with pytest.raises(check_splits.SplitOverlapError) as error:
        check_splits.check_splits(tmp_path)
    assert "UC_TRAIN_1" in str(error.value)
    (tmp_path / "eval" / "live_test_en2" / "en2_vid_2.json").unlink()

    # Channel name overlap (case-insensitive) between live_test_en2 and eval/live_test must fail.
    write_video(tmp_path / "eval" / "live_test_en2", "en2_vid_3", channel_id="UC_DIFFERENT", channel="old test channel")
    with pytest.raises(check_splits.SplitOverlapError) as error:
        check_splits.check_splits(tmp_path)
    assert "old test channel" in str(error.value)
