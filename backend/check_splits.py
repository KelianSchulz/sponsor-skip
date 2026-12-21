"""Check that no video is used in two roles: training, calibration or test.

Usage (from the backend/ folder):
    python check_splits.py
    python check_splits.py --data-dir /path/to/backend/data

Roles and the folders that belong to them:
    training     data/videos/ (minus the English test split), data/external/videos_*/,
                 and data/browser_train/*/
    test         the English test split of data/videos/ (same split as train_model.py)
                 and every data/eval/<name>/ that does not end in "_calib"
                 (de, de_ext, en, live_test, live_test_en2, ...)
    calibration  every data/eval/<name>_calib/

A video in two folders would make test or calibration numbers too optimistic
(the model has seen it), or count the same video twice. Every folder is listed
separately, so even two test folders with the same video are reported.
Additionally, channel-isolated test folders (eval/live_test_en2) are verified to
share zero channels (channel_id or channel name) with any other folder.
Exits with code 1 (and train scripts can catch SplitOverlapError) on any overlap.
"""

import argparse
import json
import sys
from pathlib import Path

import convert_external

DATA_DIR = Path(__file__).parent / "data"
CHANNEL_ISOLATED_FOLDERS = ("eval/live_test_en2",)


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


def _folder_paths_for_channels(data_dir):
    """Return {folder_name: Path} for every folder whose videos carry or map to channels."""
    paths = {}
    videos_dir = data_dir / "videos"
    if videos_dir.is_dir():
        paths["videos"] = videos_dir

    external_dir = data_dir / "external"
    if external_dir.is_dir():
        for external_folder in sorted(external_dir.glob("videos_*")):
            if external_folder.is_dir():
                paths["external/" + external_folder.name] = external_folder

    browser_train_dir = data_dir / "browser_train"
    if browser_train_dir.is_dir():
        for lang_folder in sorted(browser_train_dir.iterdir()):
            if lang_folder.is_dir():
                paths["browser_train/" + lang_folder.name] = lang_folder

    eval_dir = data_dir / "eval"
    if eval_dir.is_dir():
        for eval_folder in sorted(eval_dir.iterdir()):
            if eval_folder.is_dir():
                paths["eval/" + eval_folder.name] = eval_folder

    live_ref_dir = data_dir / "live_reference"
    if live_ref_dir.is_dir():
        paths["live_reference"] = live_ref_dir
    return paths


def _channels_by_folder(data_dir):
    """Return {folder_name: (set of channel_ids, set of lowercased channel names)}."""
    folder_paths = _folder_paths_for_channels(data_dir)
    channels = {}
    unresolved_by_id = {}

    for folder_name, folder_path in folder_paths.items():
        channel_ids = set()
        channel_names = set()
        for json_file in sorted(folder_path.glob("*.json")):
            try:
                record = json.loads(json_file.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            video_id = record.get("video_id") or json_file.stem
            channel_id = record.get("channel_id")
            channel_name = record.get("channel")
            if channel_id:
                channel_ids.add(str(channel_id))
            if channel_name:
                channel_names.add(str(channel_name).strip().lower())
            if not channel_id and not channel_name:
                unresolved_by_id.setdefault(video_id, []).append(folder_name)
        channels[folder_name] = (channel_ids, channel_names)

    # Backfill channels from local ScriptSmith metadata when present (fast no-op in unit tests).
    metadata_dir = data_dir / "external" / "scriptsmith" / "video_metadata"
    if len(unresolved_by_id) > 0 and metadata_dir.is_dir():
        import pyarrow.parquet

        for parquet_file in sorted(metadata_dir.glob("*.parquet")):
            table = pyarrow.parquet.read_table(parquet_file, columns=["id", "channel", "channel_id"])
            for row in table.to_pylist():
                video_id = row["id"]
                if video_id not in unresolved_by_id:
                    continue
                for folder_name in unresolved_by_id[video_id]:
                    if row["channel_id"]:
                        channels[folder_name][0].add(str(row["channel_id"]))
                    if row["channel"]:
                        channels[folder_name][1].add(str(row["channel"]).strip().lower())
    return channels


def find_channel_overlaps(data_dir, isolated_folders=CHANNEL_ISOLATED_FOLDERS):
    """Return [(channel_key, [isolated_folder, other_folder, ...])] for isolated folders."""
    channels = _channels_by_folder(data_dir)
    overlaps = []
    for isolated in isolated_folders:
        if isolated not in channels:
            continue
        iso_ids, iso_names = channels[isolated]
        if len(iso_ids) == 0 and len(iso_names) == 0:
            continue

        id_hits = {}
        name_hits = {}
        for other_folder, (other_ids, other_names) in channels.items():
            if other_folder == isolated:
                continue
            for cid in iso_ids & other_ids:
                id_hits.setdefault(cid, [isolated]).append(other_folder)
            for cname in iso_names & other_names:
                name_hits.setdefault(cname, [isolated]).append(other_folder)

        for cid in sorted(id_hits):
            overlaps.append(("channel_id=" + cid, id_hits[cid]))
        for cname in sorted(name_hits):
            overlaps.append(("channel=" + cname, name_hits[cname]))
    return overlaps


def check_splits(data_dir):
    """Raise SplitOverlapError if any video is in two folders or isolated channels overlap."""
    folders = ids_by_folder(data_dir)
    overlaps = find_overlaps(folders)
    if len(overlaps) > 0:
        lines = []
        for video_id, places in overlaps:
            lines.append(video_id + ": " + ", ".join(places))
        raise SplitOverlapError(str(len(overlaps)) + " video(s) in more than one folder:\n" + "\n".join(lines))

    channel_overlaps = find_channel_overlaps(data_dir)
    if len(channel_overlaps) > 0:
        lines = []
        for channel_key, places in channel_overlaps:
            lines.append(channel_key + ": " + ", ".join(places))
        raise SplitOverlapError(
            str(len(channel_overlaps)) + " channel overlap(s) with isolated test set:\n" + "\n".join(lines)
        )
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
