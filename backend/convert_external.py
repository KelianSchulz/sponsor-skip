"""Convert the public ScriptSmith/sponsorblock-youtube-metadata-2024 subtitles into our video JSON format.

Source: https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024
(CC BY 4.0). It has timed YouTube auto-captions for SponsorBlock videos, but no
sponsor times. Those come from the public SponsorBlock API (sponsor.ajay.app,
CC BY-NC-SA 4.0), exactly like in collect_dataset.py. No request goes to YouTube.

Usage (after downloading the subtitles/ and video_metadata/ parquet files into data/external/scriptsmith/):
    python convert_external.py --language en --max-videos 150

Needs pyarrow (to read the parquet files). The output folder data/external/
is gitignored: the captions are third-party content.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import collect_dataset
import train_model

DATA_DIR = Path(__file__).parent / "data"
# Be polite to the free SponsorBlock API.
DELAY_SECONDS = 0.2


def ids_in_folder(folder):
    """IDs of all saved videos (file names) and of video_ids.txt, if present."""
    video_ids = set()
    if not folder.exists():
        return video_ids
    for json_file in folder.glob("*.json"):
        video_ids.add(json_file.stem)
    ids_file = folder / "video_ids.txt"
    if ids_file.exists():
        for line in ids_file.read_text().splitlines():
            line = line.strip()
            if line != "":
                video_ids.add(line)
    return video_ids


def english_test_split_ids(videos_dir):
    """IDs of the 16 English test videos (same split call as train_model.main)."""
    videos = train_model.load_videos(videos_dir)
    train_videos, test_videos = train_model.split_videos(videos, train_model.TEST_FRACTION, train_model.SPLIT_SEED)
    test_ids = set()
    for video in test_videos:
        test_ids.add(video["video_id"])
    return test_ids


def excluded_video_ids(data_dir):
    """Every ID an external video must not have.

    - all eval sets (data/eval/<language>/, e.g. de and de_calib): they are test data.
    - all of data/videos: duplicates would count twice, and the 16 English test
      videos are part of it. The test split is added explicitly as well, so the
      rule still holds if data/videos ever changes.
    """
    excluded = set()
    eval_dir = data_dir / "eval"
    if eval_dir.exists():
        for language_dir in eval_dir.iterdir():
            if language_dir.is_dir():
                excluded = excluded | ids_in_folder(language_dir)
    videos_dir = data_dir / "videos"
    excluded = excluded | ids_in_folder(videos_dir)
    if videos_dir.exists():
        excluded = excluded | english_test_split_ids(videos_dir)
    return excluded


def remove_excluded_videos(videos, excluded_ids):
    """Return (kept_videos, removed_count). Videos are dicts with a "video_id"."""
    kept_videos = []
    removed_count = 0
    for video in videos:
        if video["video_id"] in excluded_ids:
            removed_count += 1
            continue
        kept_videos.append(video)
    return kept_videos, removed_count


def captions_to_snippets(caption_segments):
    """Turn YouTube auto-caption cues into snippets without repeated lines.

    Auto-captions "roll": each cue shows the previous line again plus one new
    line, and between cues there are 10 ms cues that repeat a line. We keep each
    new line once, starting at the start of the cue where it first appears.
    """
    lines_with_start = []
    last_line = None
    second_last_line = None
    for cue in caption_segments:
        for line in cue["text"].split("\n"):
            line = line.strip()
            if line == "":
                continue
            # A line seen in one of the last two kept lines is a repetition.
            if line == last_line or line == second_last_line:
                continue
            lines_with_start.append((line, cue["start"]))
            second_last_line = last_line
            last_line = line

    snippets = []
    for index in range(len(lines_with_start)):
        line, start = lines_with_start[index]
        # The line lasts until the next one starts (the last one gets 2 s).
        if index + 1 < len(lines_with_start):
            duration = lines_with_start[index + 1][1] - start
        else:
            duration = 2.0
        snippets.append({"text": line, "start": start, "duration": max(duration, 0.0)})
    return snippets


def fetch_sponsor_segments(video_id):
    """Ask SponsorBlock (not YouTube) for the sponsor segments of one video, filtered like collect_dataset."""
    # The API wants the first characters of the SHA-256 hash of the video ID.
    hash_prefix = hashlib.sha256(video_id.encode("utf-8")).hexdigest()[:4]
    for entry in collect_dataset.fetch_sponsorblock_videos(hash_prefix):
        if entry["videoID"] == video_id:
            return collect_dataset.filter_sponsor_segments(entry["segments"])
    return []


def base_language(language_code):
    """ "en-US" -> "en". Codes like "en-ehkg1hFWq8A" are auto-translations and give None."""
    if language_code is None:
        return None
    parts = language_code.split("-")
    if len(parts) == 1:
        return parts[0]
    # Region codes are 2 letters (en-GB); longer suffixes mark translated tracks.
    if len(parts[1]) == 2:
        return parts[0]
    return None


def load_original_languages(source_dir):
    """video_id -> spoken language from the metadata files (to skip auto-translated captions)."""
    import pyarrow.parquet

    languages = {}
    for parquet_file in sorted((source_dir / "video_metadata").glob("*.parquet")):
        table = pyarrow.parquet.read_table(parquet_file, columns=["id", "language"])
        ids = table.column("id").to_pylist()
        video_languages = table.column("language").to_pylist()
        for index in range(len(ids)):
            languages[ids[index]] = base_language(video_languages[index])
    return languages


def candidate_rows(source_dir, target_language, excluded_ids):
    """Yield subtitle rows in the target language whose video is spoken in that language."""
    # Imported here so the rest of the module (and its tests) work without pyarrow.
    import pyarrow.parquet

    original_languages = load_original_languages(source_dir)
    for parquet_file in sorted((source_dir / "subtitles").glob("*.parquet")):
        table = pyarrow.parquet.read_table(parquet_file)
        for row in table.to_pylist():
            if row["video_id"] in excluded_ids:
                continue
            if base_language(row["language"]) != target_language:
                continue
            if original_languages.get(row["video_id"]) != target_language:
                continue
            yield row


def convert(data_dir, target_language, max_videos):
    source_dir = data_dir / "external" / "scriptsmith"
    output_dir = data_dir / "external" / ("videos_" + target_language)
    output_dir.mkdir(parents=True, exist_ok=True)
    excluded_ids = excluded_video_ids(data_dir)
    already_saved = ids_in_folder(output_dir)
    saved_count = len(already_saved)
    checked_count = 0
    for row in candidate_rows(source_dir, target_language, excluded_ids):
        if saved_count >= max_videos:
            break
        if row["video_id"] in already_saved:
            continue
        checked_count += 1
        sponsor_segments = fetch_sponsor_segments(row["video_id"])
        time.sleep(DELAY_SECONDS)
        if len(sponsor_segments) == 0:
            continue
        snippets = captions_to_snippets(json.loads(row["segments_json"]))
        if len(snippets) == 0:
            continue
        labelled_snippets = collect_dataset.label_snippets(snippets, sponsor_segments)
        collect_dataset.save_video(output_dir, row["video_id"], target_language, sponsor_segments, labelled_snippets)
        saved_count += 1
        print(saved_count, row["video_id"], len(sponsor_segments), "segments")
    print("Checked", checked_count, "new videos, now", saved_count, "in", output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--language", choices=["en", "de"], default="en")
    parser.add_argument("--max-videos", type=int, default=150)
    # A worktree has no data of its own, so the data folder can be given.
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    arguments = parser.parse_args()
    convert(arguments.data_dir, arguments.language, arguments.max_videos)


if __name__ == "__main__":
    main()
