"""Split converted external videos of one language into a calibration and a test set.

Usage (after `python convert_external.py --language de --max-videos 100000`):
    python build_external_eval.py --language de --calib-total 25

Moves the videos from data/external/videos_<language>/ (the pool) into
    data/eval/<language>_calib/  until it holds --calib-total videos (existing ones stay)
    data/eval/<language>_ext/    all other pool videos: an extra test set
and writes video_ids.txt in both folders. The assignment is a seeded shuffle of
the sorted pool IDs, so the same pool always gives the same split. Videos are
moved, not copied: each video lives in exactly one folder, which is what
check_splits.py checks afterwards.
"""

import argparse
import random
from pathlib import Path

import check_splits
import convert_external

DATA_DIR = Path(__file__).parent / "data"
ASSIGNMENT_SEED = 2024


def assign_pool(pool_ids, calib_count, seed):
    """Return (calib_ids, test_ids) as sorted lists. calib_count may be 0."""
    # Sorting first makes the result independent of the file system order.
    shuffled_ids = sorted(pool_ids)
    random.Random(seed).shuffle(shuffled_ids)
    calib_count = max(0, min(calib_count, len(shuffled_ids)))
    calib_ids = sorted(shuffled_ids[:calib_count])
    test_ids = sorted(shuffled_ids[calib_count:])
    return calib_ids, test_ids


def write_video_ids_file(folder):
    """video_ids.txt = every video JSON in the folder plus IDs listed there before."""
    all_ids = convert_external.ids_in_folder(folder)
    (folder / "video_ids.txt").write_text("\n".join(sorted(all_ids)) + "\n")


def move_videos(video_ids, from_folder, to_folder):
    to_folder.mkdir(parents=True, exist_ok=True)
    for video_id in video_ids:
        file_name = video_id + ".json"
        (from_folder / file_name).rename(to_folder / file_name)


def build(data_dir, language, calib_total, seed):
    pool_dir = data_dir / "external" / ("videos_" + language)
    calib_dir = data_dir / "eval" / (language + "_calib")
    test_dir = data_dir / "eval" / (language + "_ext")

    pool_ids = set()
    for json_file in pool_dir.glob("*.json"):
        pool_ids.add(json_file.stem)
    # convert_external already excludes eval IDs; this guards against a pool
    # that was filled by hand or by an older version.
    already_in_eval = pool_ids & convert_external.excluded_video_ids(data_dir, ignored_folder=pool_dir)
    if len(already_in_eval) > 0:
        raise ValueError("Pool videos already used elsewhere: " + ", ".join(sorted(already_in_eval)))

    existing_calib_count = len(convert_external.ids_in_folder(calib_dir))
    calib_ids, test_ids = assign_pool(pool_ids, calib_total - existing_calib_count, seed)
    move_videos(calib_ids, pool_dir, calib_dir)
    move_videos(test_ids, pool_dir, test_dir)
    write_video_ids_file(calib_dir)
    write_video_ids_file(test_dir)
    print("Moved", len(calib_ids), "to", calib_dir, "- now", len(convert_external.ids_in_folder(calib_dir)))
    print("Moved", len(test_ids), "to", test_dir, "- now", len(convert_external.ids_in_folder(test_dir)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--language", choices=["de"], default="de")
    parser.add_argument("--calib-total", type=int, default=25)
    parser.add_argument("--seed", type=int, default=ASSIGNMENT_SEED)
    # A worktree has no data of its own, so the data folder can be given.
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    arguments = parser.parse_args()
    build(arguments.data_dir, arguments.language, arguments.calib_total, arguments.seed)
    # Fails loudly if the new sets overlap with training or other test data.
    check_splits.main_for(arguments.data_dir)


if __name__ == "__main__":
    main()
