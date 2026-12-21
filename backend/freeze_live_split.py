"""Freeze the live evaluation set into disjoint calibration and test folders.

Usage (from backend/):
    python freeze_live_split.py --min-test 44

Moves backend/data/eval/live/*.json into:
  - backend/data/eval/live_calib/*.json  (calibration; rules/hyperparameters may be tuned here)
  - backend/data/eval/live_test/*.json   (held-out test; measured ONCE at the end)

And writes sorted video_ids.txt into both folders (tracked in git; JSONs stay gitignored).

Rules:
  1. All existing v7 live_calib videos (evaluate.is_live_calibration_video == True
     among previously collected videos, incl. 1RsKsEpUH3c and XPct6sCkkpU) stay in
     live_calib so no previously inspected video enters the test set.
  2. All existing v7 live_test videos stay in live_test so no previously measured
     test video leaks into calibration.
  3. New videos are assigned deterministically (grouped by channel within each
     language so channels stay as disjoint as possible across calib/test) until
     live_test has at least min_test videos balanced across EN and DE.
"""

import argparse
import json
from pathlib import Path
import random
import shutil

import evaluate

DEFAULT_EVAL_DIR = Path(__file__).parent / "data" / "eval"
SPLIT_SEED = 42


def load_live_records(live_dir):
    records = []
    for json_file in sorted(live_dir.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        records.append((json_file, data))
    return records


def assign_live_split(records, min_test=44, pinned_calib_ids=None, pinned_test_ids=None, seed=SPLIT_SEED):
    """Return (calib_records, test_records) balanced by language and grouped by channel."""
    pinned_calib = set(pinned_calib_ids or []) | set(evaluate.LIVE_INSPECTED_VIDEO_IDS)
    pinned_test = set(pinned_test_ids or []) - pinned_calib

    calib = []
    test = []
    unassigned_by_lang = {}

    for item in records:
        _path, data = item
        vid = data["video_id"]
        lang = data.get("language") or "unknown"
        if vid in pinned_calib:
            calib.append(item)
        elif vid in pinned_test:
            test.append(item)
        else:
            unassigned_by_lang.setdefault(lang, []).append(item)

    # Compute per-language targets for live_test (balanced across en/de).
    total_count = len(records)
    target_test_total = min(total_count - len(calib), max(min_test, len(test)))
    languages = sorted(unassigned_by_lang.keys())
    per_lang_counts = {}
    for _p, data in records:
        lang = data.get("language") or "unknown"
        per_lang_counts[lang] = per_lang_counts.get(lang, 0) + 1

    # Aim for an even split of live_test across languages (e.g. 22 EN + 22 DE = 44).
    target_test_by_lang = {}
    if len(languages) > 0:
        base_share = target_test_total // len(languages)
        remainder = target_test_total - base_share * len(languages)
        for index, lang in enumerate(languages):
            target_test_by_lang[lang] = base_share + (1 if index < remainder else 0)

    rng = random.Random(seed)
    for lang in languages:
        already_test_lang = 0
        for _p, data in test:
            if (data.get("language") or "unknown") == lang:
                already_test_lang += 1
        needed_for_test = max(0, target_test_by_lang.get(lang, 0) - already_test_lang)

        # Group unassigned videos of this language by channel so channels stay disjoint across splits.
        groups_by_channel = {}
        for item in unassigned_by_lang[lang]:
            _p, data = item
            channel_key = data.get("channel_id") or data.get("channel") or data["video_id"]
            groups_by_channel.setdefault(channel_key, []).append(item)

        channel_keys = sorted(groups_by_channel.keys())
        rng.shuffle(channel_keys)

        # Channels that already have a video in calib go to calib first; those in test go to test first.
        calib_channels = set()
        for _p, data in calib:
            ch = data.get("channel_id") or data.get("channel")
            if ch:
                calib_channels.add(ch)
        test_channels = set()
        for _p, data in test:
            ch = data.get("channel_id") or data.get("channel")
            if ch:
                test_channels.add(ch)

        ordered_groups = []
        # Priority 0: channel already in test; Priority 1: brand-new channel; Priority 2: channel already in calib.
        for priority in (0, 1, 2):
            for key in channel_keys:
                in_test = key in test_channels
                in_calib = key in calib_channels
                if priority == 0 and in_test and not in_calib:
                    ordered_groups.append(groups_by_channel[key])
                elif priority == 1 and not in_test and not in_calib:
                    ordered_groups.append(groups_by_channel[key])
                elif priority == 2 and in_calib:
                    ordered_groups.append(groups_by_channel[key])

        added_to_test = 0
        for group in ordered_groups:
            if added_to_test < needed_for_test:
                for item in group:
                    if added_to_test < needed_for_test:
                        test.append(item)
                        added_to_test += 1
                    else:
                        calib.append(item)
            else:
                calib.extend(group)

    calib.sort(key=lambda item: item[1]["video_id"])
    test.sort(key=lambda item: item[1]["video_id"])
    return calib, test


def write_ids_file(folder):
    ids = sorted(path.stem for path in folder.glob("*.json"))
    (folder / "video_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    return ids


def freeze(eval_dir, min_test=44, v7_cutoff_iso="2026-12-21T00:00:00"):
    live_dir = eval_dir / "live"
    calib_dir = eval_dir / "live_calib"
    test_dir = eval_dir / "live_test"
    records = load_live_records(live_dir)
    if len(records) == 0:
        raise ValueError("No live JSON files found in " + str(live_dir))

    # Pin the original 22 v7 videos (collected before 2026-12-21) to their v7 split roles.
    pinned_calib_ids = set()
    pinned_test_ids = set()
    for _path, data in records:
        collected_at = str(data.get("collected_at") or "")
        vid = data["video_id"]
        if collected_at and collected_at < v7_cutoff_iso:
            if evaluate.is_live_calibration_video(vid):
                pinned_calib_ids.add(vid)
            else:
                pinned_test_ids.add(vid)

    calib, test = assign_live_split(
        records,
        min_test=min_test,
        pinned_calib_ids=pinned_calib_ids,
        pinned_test_ids=pinned_test_ids,
    )

    calib_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    for src_path, data in calib:
        shutil.move(str(src_path), str(calib_dir / (data["video_id"] + ".json")))
    for src_path, data in test:
        shutil.move(str(src_path), str(test_dir / (data["video_id"] + ".json")))

    calib_ids = write_ids_file(calib_dir)
    test_ids = write_ids_file(test_dir)
    if live_dir.exists() and len(list(live_dir.iterdir())) == 0:
        live_dir.rmdir()

    def lang_summary(items):
        counts = {}
        channels = set()
        for _p, data in items:
            lang = data.get("language") or "unknown"
            counts[lang] = counts.get(lang, 0) + 1
            ch = data.get("channel_id") or data.get("channel")
            if ch:
                channels.add(ch)
        return counts, len(channels)

    c_langs, c_ch = lang_summary(calib)
    t_langs, t_ch = lang_summary(test)
    print(f"Frozen live_calib: {len(calib_ids)} videos ({c_langs}, {c_ch} channels)")
    print(f"Frozen live_test:  {len(test_ids)} videos ({t_langs}, {t_ch} channels)")
    return calib_ids, test_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--min-test", type=int, default=44)
    args = parser.parse_args()
    freeze(args.eval_dir, min_test=args.min_test)


if __name__ == "__main__":
    main()
