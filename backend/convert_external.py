"""Convert the public ScriptSmith/sponsorblock-youtube-metadata-2024 subtitles into our video JSON format.

Source: https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024
(CC BY 4.0). It has timed YouTube auto-captions for SponsorBlock videos, but no
sponsor times. Those come from the public SponsorBlock API (sponsor.ajay.app,
CC BY-NC-SA 4.0), exactly like in collect_dataset.py. No request goes to YouTube.

Usage (after downloading the subtitles/ and video_metadata/ parquet files into data/external/scriptsmith/):
    python convert_external.py --language en --max-videos 150
    python convert_external.py --language en --max-videos 100000 --max-minutes 10 --delay 0.1
    python convert_external.py --language de --max-videos 100000   # all German videos -> data/external/videos_de/

All parquet parts in subtitles/ are read. Videos without a sponsor segment are
remembered in <output-dir>/no_sponsor_ids.txt, so a second run skips them.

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
# Lives next to the converted videos (gitignored like them).
NO_SPONSOR_FILE_NAME = "no_sponsor_ids.txt"
# Short words that are common in titles of one language and rare in the other.
TITLE_WORDS = {
    "de": {
        "der", "die", "das", "und", "ist", "ein", "eine", "nicht", "mit", "für", "von", "zu", "den",
        "dem", "im", "auf", "wie", "was", "wird", "ich", "ihr", "wir", "warum", "wieso", "jetzt",
        "dieses", "diese", "über", "aus", "noch", "nur", "kein", "keine", "sich", "es",
    },
    "en": {
        "the", "and", "is", "of", "to", "in", "for", "with", "how", "why", "what", "this", "my",
        "you", "your", "it", "on", "at", "a", "an", "are", "can", "i", "we", "best", "from",
    },
}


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


def excluded_video_ids(data_dir, ignored_folder=None):
    """Every ID an external video must not have.

    - all eval sets (data/eval/<name>/, e.g. de, de_ext and de_calib): test or calibration data.
    - all of data/videos: duplicates would count twice, and the 16 English test
      videos are part of it. The test split is added explicitly as well, so the
      rule still holds if data/videos ever changes.
    - all converted external folders (data/external/videos_<language>/): a
      video converted for one language must not show up again in another set.

    ignored_folder (optional) is left out, e.g. a pool whose own videos are checked.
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
    external_dir = data_dir / "external"
    if external_dir.exists():
        for external_folder in external_dir.glob("videos_*"):
            if external_folder.is_dir() and external_folder != ignored_folder:
                excluded = excluded | ids_in_folder(external_folder)
    browser_train_dir = data_dir / "browser_train"
    if browser_train_dir.exists():
        for lang_folder in browser_train_dir.iterdir():
            if lang_folder.is_dir() and lang_folder != ignored_folder:
                excluded = excluded | ids_in_folder(lang_folder)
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


def guess_language_from_title(title):
    """ "de", "en" or None, from short function words in the video title.

    Used only when the metadata has no language: that is the case for about 40 %
    of the videos (e.g. most German news and gaming channels), so without this
    fallback almost no German video would be found.
    """
    if title is None:
        return None
    hit_counts = {}
    for language in TITLE_WORDS:
        hit_counts[language] = 0
    for word in title.lower().split():
        # Strip punctuation at the edges, e.g. "Test:" -> "test".
        word = word.strip(".,:;!?\"'()[]|-–")
        for language in TITLE_WORDS:
            if word in TITLE_WORDS[language]:
                hit_counts[language] += 1
    # Umlauts and ß are a strong hint for German.
    for character in "äöüß":
        if character in title.lower():
            hit_counts["de"] += 1
    best_language = None
    best_count = 0
    for language in hit_counts:
        if hit_counts[language] > best_count:
            best_language = language
            best_count = hit_counts[language]
        elif hit_counts[language] == best_count:
            # A tie means we cannot tell.
            best_language = None
    if best_count == 0:
        return None
    return best_language


def load_original_languages(source_dir):
    """video_id -> spoken language from the metadata files (to skip auto-translated captions)."""
    import pyarrow.parquet

    languages = {}
    for parquet_file in sorted((source_dir / "video_metadata").glob("*.parquet")):
        table = pyarrow.parquet.read_table(parquet_file, columns=["id", "language", "title"])
        ids = table.column("id").to_pylist()
        video_languages = table.column("language").to_pylist()
        titles = table.column("title").to_pylist()
        for index in range(len(ids)):
            if video_languages[index] is None:
                languages[ids[index]] = guess_language_from_title(titles[index])
            else:
                languages[ids[index]] = base_language(video_languages[index])
    return languages


def is_candidate(video_id, caption_language, target_language, original_languages, excluded_ids):
    """True if this caption track is worth a SponsorBlock request.

    The caption track must be in the target language (not auto-translated) and
    the video itself must be spoken in it: a German track of an English video
    is usually a translation, which would not test real German speech.
    """
    if video_id in excluded_ids:
        return False
    if base_language(caption_language) != target_language:
        return False
    if original_languages.get(video_id) != target_language:
        return False
    return True


def candidate_rows(source_dir, target_language, excluded_ids):
    """Yield subtitle rows (dicts) of all parquet parts that pass is_candidate, each video once."""
    # Imported here so the rest of the module (and its tests) work without pyarrow.
    import pyarrow.parquet

    original_languages = load_original_languages(source_dir)
    seen_ids = set()
    for parquet_file in sorted((source_dir / "subtitles").glob("*.parquet")):
        parquet = pyarrow.parquet.ParquetFile(parquet_file)
        # iter_batches reads the file piece by piece: one part is ~1 GB, too
        # much to hold in memory at once. full_text is not needed (the timed
        # captions are in segments_json), so it is not read at all.
        batches = parquet.iter_batches(batch_size=500, columns=["video_id", "language", "segments_json"])
        for batch in batches:
            for row in batch.to_pylist():
                if row["video_id"] in seen_ids:
                    continue
                if not is_candidate(row["video_id"], row["language"], target_language, original_languages, excluded_ids):
                    continue
                seen_ids.add(row["video_id"])
                yield row


def read_id_list(file_path):
    """IDs from a text file with one ID per line (empty set if the file is missing)."""
    video_ids = set()
    if not file_path.exists():
        return video_ids
    for line in file_path.read_text().splitlines():
        line = line.strip()
        if line != "":
            video_ids.add(line)
    return video_ids


def convert(data_dir, target_language, max_videos, output_dir=None, max_minutes=None, delay_seconds=DELAY_SECONDS):
    """Convert candidates until max_videos are saved, all are checked, or max_minutes are over."""
    source_dir = data_dir / "external" / "scriptsmith"
    if output_dir is None:
        output_dir = data_dir / "external" / ("videos_" + target_language)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Videos SponsorBlock has no (usable) sponsor segment for. Remembered so a
    # second run does not ask for them again.
    no_sponsor_file = output_dir / NO_SPONSOR_FILE_NAME
    no_sponsor_ids = read_id_list(no_sponsor_file)
    excluded_ids = excluded_video_ids(data_dir) | no_sponsor_ids
    saved_count = len(ids_in_folder(output_dir))
    checked_count = 0
    remaining_count = 0
    stopped_by_time = False
    start_time = time.monotonic()
    for row in candidate_rows(source_dir, target_language, excluded_ids):
        # Once a limit is reached, the loop only counts the candidates that are left.
        if saved_count >= max_videos or stopped_by_time:
            remaining_count += 1
            continue
        if max_minutes is not None and time.monotonic() - start_time > max_minutes * 60:
            stopped_by_time = True
            remaining_count += 1
            continue
        checked_count += 1
        sponsor_segments = fetch_sponsor_segments(row["video_id"])
        time.sleep(delay_seconds)
        snippets = captions_to_snippets(json.loads(row["segments_json"]))
        if len(sponsor_segments) == 0 or len(snippets) == 0:
            with open(no_sponsor_file, "a") as file:
                file.write(row["video_id"] + "\n")
            continue
        labelled_snippets = collect_dataset.label_snippets(snippets, sponsor_segments)
        collect_dataset.save_video(output_dir, row["video_id"], target_language, sponsor_segments, labelled_snippets)
        saved_count += 1
        print(saved_count, row["video_id"], len(sponsor_segments), "segments", flush=True)
    print("Checked", checked_count, "new videos, now", saved_count, "in", output_dir)
    print("Remembered without sponsor segment:", len(read_id_list(no_sponsor_file)))
    print("Candidates left unchecked:", remaining_count)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--language", choices=["en", "de"], default="en")
    parser.add_argument("--max-videos", type=int, default=150)
    # A worktree has no data of its own, so the data folder can be given.
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    # Default: data/external/videos_<language>/ inside the data folder.
    parser.add_argument("--output-dir", type=Path, default=None)
    # Stops asking SponsorBlock after this many minutes; a later run continues.
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--delay", type=float, default=DELAY_SECONDS)
    arguments = parser.parse_args()
    convert(
        arguments.data_dir,
        arguments.language,
        arguments.max_videos,
        arguments.output_dir,
        arguments.max_minutes,
        arguments.delay,
    )


if __name__ == "__main__":
    main()
