"""Check that no video is used in two roles: training, calibration or test.

Usage (from the backend/ folder):
    python check_splits.py
    python check_splits.py --data-dir /path/to/backend/data

Roles and the folders that belong to them:
    training     data/videos/ (minus the English test split) and data/external/videos_*/
    test         the English test split of data/videos/ (same split as train_model.py)
                 and every data/eval/<name>/ that does not end in "_calib" (de, de_ext, en, ...)
    calibration  every data/eval/<name>_calib/

A video in two folders would make test or calibration numbers too optimistic
(the model has seen it), or count the same video twice. Every folder is listed
separately, so even two test folders with the same video are reported.
Exits with code 1 (and train scripts can catch SplitOverlapError) on any overlap.
"""

import argparse
import sys
from pathlib import Path

import convert_external

DATA_DIR = Path(__file__).parent / "data"


class SplitOverlapError(Exception):
    """At least one video ID is in more than one folder / role."""


def ids_by_folder(data_dir):
    """Return {folder name: (role, set of IDs)} for every folder that holds videos."""
    folders = {}
    videos_dir = data_dir / "videos"
    if videos_dir.exists():
        training_ids = convert_external.ids_in_folder(videos_dir)
        english_test_ids = convert_external.english_test_split_ids(videos_dir)
        # The test split is part of data/videos/, so it is taken out of the
        # training set here; otherwise it would always "overlap" with itself.
        folders["videos (train split)"] = ("training", training_ids - english_test_ids)
        folders["videos (English test split)"] = ("test", english_test_ids)

    external_dir = data_dir / "external"
    if external_dir.exists():
        for external_folder in sorted(external_dir.glob("videos_*")):
            if external_folder.is_dir():
                folders["external/" + external_folder.name] = ("training", convert_external.ids_in_folder(external_folder))

    browser_train_dir = data_dir / "browser_train"
    if browser_train_dir.exists():
        for lang_folder in sorted(browser_train_dir.iterdir()):
            if lang_folder.is_dir():
                folders["browser_train/" + lang_folder.name] = ("training", convert_external.ids_in_folder(lang_folder))

    eval_dir = data_dir / "eval"
    if eval_dir.exists():
        for eval_folder in sorted(eval_dir.iterdir()):
            if not eval_folder.is_dir():
                continue
            if eval_folder.name.endswith("_calib"):
                role = "calibration"
            else:
                role = "test"
            folders["eval/" + eval_folder.name] = (role, convert_external.ids_in_folder(eval_folder))
    return folders


def find_overlaps(folders):
    """Return [(video_id, ["folder (role)", ...])] for every ID found in more than one folder."""
    places_by_id = {}
    for folder_name, (role, video_ids) in folders.items():
        for video_id in video_ids:
            # setdefault returns the existing list, or stores and returns a new empty one.
            places_by_id.setdefault(video_id, []).append(folder_name + " (" + role + ")")

    overlaps = []
    for video_id in sorted(places_by_id):
        places = places_by_id[video_id]
        if len(places) > 1:
            overlaps.append((video_id, places))
    return overlaps


def check_splits(data_dir):
    """Raise SplitOverlapError if any video is in two folders. Returns the folder summary otherwise."""
    folders = ids_by_folder(data_dir)
    overlaps = find_overlaps(folders)
    if len(overlaps) > 0:
        lines = []
        for video_id, places in overlaps:
            lines.append(video_id + ": " + ", ".join(places))
        raise SplitOverlapError(str(len(overlaps)) + " video(s) in more than one folder:\n" + "\n".join(lines))
    return folders


def main_for(data_dir):
    try:
        folders = check_splits(data_dir)
    except SplitOverlapError as error:
        print("FAILED:", error)
        sys.exit(1)
    for folder_name, (role, video_ids) in folders.items():
        print(f"{role:12} {len(video_ids):5}  {folder_name}")
    print("OK: no video is in more than one folder.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # A worktree has no data of its own, so the data folder can be given.
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    arguments = parser.parse_args()
    main_for(arguments.data_dir)


if __name__ == "__main__":
    main()
