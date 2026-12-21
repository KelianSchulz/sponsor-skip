"""Collect transcripts labelled with SponsorBlock sponsor times.

Usage (from the backend/ folder):
    python collect_dataset.py --count 150                                   # English training data
    python collect_dataset.py --language en --output-dir data/eval/en --count 25
    python collect_dataset.py --language de --output-dir data/eval/de --count 25

German evaluation data is split in two folders:
    data/eval/de_calib/  calibration split for the per-language thresholds
                         (the first 10 German videos collected)
    data/eval/de/        German test set, never used for calibration

Each video is saved as {output-dir}/{video_id}.json. The script can be stopped
and started again at any time (also days later, e.g. after a YouTube block):
videos that are already saved anywhere (training or evaluation), or were
already rejected for this language, are not requested again.
"""

import argparse
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from youtube_transcript_api import CouldNotRetrieveTranscript

import transcript

SPONSORBLOCK_URL = "https://sponsor.ajay.app/api/skipSegments/"
# Generic name on purpose: identifies the tool, not the person running it.
USER_AGENT = "sponsor-skip-dataset-collector"

# One language per run. The training data is English only; German videos are
# collected only as an evaluation set (cross-lingual transfer of embed).
# Regional codes like "en-US" or "de-AT" are used by some manual captions.
LANGUAGE_CODES = {
    "en": ["en", "en-US", "en-GB"],
    "de": ["de", "de-DE", "de-AT", "de-CH"],
}

DATA_DIR = Path(__file__).parent / "data"
# Training videos. Evaluation videos go to data/eval/{language}/ instead.
VIDEOS_DIR = DATA_DIR / "videos"
EVAL_DIR = DATA_DIR / "eval"
# Committed to git, so the training set can be rebuilt without the transcripts themselves.
VIDEO_IDS_FILE = DATA_DIR / "video_ids.txt"
# Rejected videos with the reason, e.g. "abc123 other:fr". Shared by all runs:
# skip_reason_applies() decides per language which lines still count.
SKIPPED_IDS_FILE = DATA_DIR / "skipped_video_ids.txt"

# Optional YouTube Data API key (see .env.example). Without it the language
# pre-check is skipped and the transcript request decides, as before.
ENV_FILE = Path(__file__).parent / ".env"
YOUTUBE_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"
# Maximum number of IDs the API accepts in one videos.list call.
YOUTUBE_BATCH_SIZE = 50

# Real sponsor reads almost always take longer than this. Shorter "sponsor"
# segments were mostly wrong in our sample (e.g. 4.6 s of intro music).
MIN_SEGMENT_SECONDS = 10


def random_hash_prefix(random_generator):
    """Return a random 4-character hex string, e.g. "a1b2"."""
    number = random_generator.randrange(16**4)
    # "04x" = hexadecimal, padded with zeros to 4 characters.
    return format(number, "04x")


def fetch_sponsorblock_videos(hash_prefix):
    """Ask SponsorBlock for all videos whose SHA-256 hash of the video ID starts with hash_prefix.

    This endpoint exists for privacy (the client does not reveal which video it
    watches), but for us it is a free random sample of videos that have segments.
    Returns a list of {"videoID": ..., "segments": [...]}.
    """
    query = urllib.parse.urlencode({"categories": '["sponsor"]'})
    url = SPONSORBLOCK_URL + hash_prefix + "?" + query
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        # SponsorBlock answers 404 when no video matches the prefix.
        if error.code == 404:
            return []
        raise


class YouTubeApiError(Exception):
    """The YouTube Data API refused the request (wrong key, quota used up, ...)."""


def load_env_file(path):
    """Read simple KEY=VALUE lines. Empty lines and lines starting with # are ignored.

    Deliberately minimal (no quotes, no multi-line values) instead of a new
    dependency: we only need one key.
    """
    values = {}
    if not path.exists():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if line == "" or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        # partition splits at the FIRST "=", so a value may contain "=" itself.
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


def get_youtube_api_key():
    """Return the API key, or None. A key exported in the terminal wins over .env."""
    api_key = os.environ.get("YOUTUBE_API_KEY")
    if not api_key:
        api_key = load_env_file(ENV_FILE).get("YOUTUBE_API_KEY")
    if not api_key:
        return None
    return api_key


def split_into_batches(items, batch_size):
    batches = []
    # range(start, stop, step): 0, 50, 100, ... ; [i:i + 50] takes up to 50 items.
    for start_index in range(0, len(items), batch_size):
        batches.append(items[start_index:start_index + batch_size])
    return batches


def fetch_video_languages(video_ids, api_key):
    """Return {video_id: language or None} for up to 50 videos in one API call.

    Videos that no longer exist or are private are missing from the result.
    """
    query = urllib.parse.urlencode({"part": "snippet", "id": ",".join(video_ids), "key": api_key})
    request = urllib.request.Request(YOUTUBE_VIDEOS_URL + "?" + query, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read())
    except urllib.error.HTTPError as error:
        # Never print the URL or the original error: the URL contains the API key.
        raise YouTubeApiError(read_api_error_message(error)) from None

    languages = {}
    for item in data.get("items", []):
        snippet = item.get("snippet", {})
        # The spoken language is what matters for the transcript; defaultLanguage
        # (language of title/description) is only the fallback.
        language = snippet.get("defaultAudioLanguage") or snippet.get("defaultLanguage")
        languages[item["id"]] = language
    return languages


def read_api_error_message(http_error):
    """Google puts a readable reason into the JSON body, e.g. "API key not valid"."""
    try:
        body = json.loads(http_error.read())
        return "HTTP " + str(http_error.code) + ": " + body["error"]["message"]
    except (ValueError, KeyError):
        return "HTTP " + str(http_error.code)


def classify_language(language, target_language):
    """Return "match" (the language we collect), "unknown" (no language set) or "other"."""
    if not language:
        return "unknown"
    # "de-AT" counts as "de": only the part before the "-" matters.
    if language.lower().split("-")[0] == target_language:
        return "match"
    return "other"


def filter_by_language(video_ids, api_key, target_language):
    """Return (ids_to_keep, ids_to_skip, counts).

    Kept: the target language. Videos without a language are kept only for
    English (see below); the transcript request decides those.
    Skipped: another language, or not returned by the API (deleted/private).
    ids_to_skip holds (video_id, reason) tuples, e.g. ("abc123", "other:fr").
    """
    ids_to_keep = []
    ids_to_skip = []
    counts = {"match": 0, "unknown": 0, "other": 0, "not found": 0}

    for batch in split_into_batches(video_ids, YOUTUBE_BATCH_SIZE):
        languages = fetch_video_languages(batch, api_key)
        for video_id in batch:
            if video_id not in languages:
                counts["not found"] += 1
                ids_to_skip.append((video_id, "not-found"))
                continue
            language = languages[video_id]
            category = classify_language(language, target_language)
            counts[category] += 1
            if category == "match":
                ids_to_keep.append(video_id)
            elif category == "other":
                ids_to_skip.append((video_id, "other:" + language))
            elif target_language == "en":
                # Most videos without a language are English, so asking YouTube is worth it.
                ids_to_keep.append(video_id)
            # Otherwise (no language set, collecting German): neither kept nor
            # remembered. Almost all would be wasted transcript requests, and
            # the next run re-checks them through the cheap Data API anyway.

    return ids_to_keep, ids_to_skip, counts


def filter_sponsor_segments(raw_segments):
    """Keep only trustworthy sponsor segments, as plain {"start", "end"} dicts."""
    sponsor_segments = []
    for raw_segment in raw_segments:
        if raw_segment["category"] != "sponsor":
            continue
        # Other action types (e.g. "mute") do not mark a block to skip.
        if raw_segment["actionType"] != "skip":
            continue
        # Negative votes mean the community considers the segment wrong.
        if raw_segment["votes"] < 0:
            continue
        start, end = raw_segment["segment"]
        if end - start < MIN_SEGMENT_SECONDS:
            continue
        sponsor_segments.append({"start": start, "end": end})
    return sponsor_segments


def is_inside_any_segment(seconds, segments):
    for segment in segments:
        if segment["start"] <= seconds < segment["end"]:
            return True
    return False


def label_snippets(snippets, sponsor_segments):
    """Return copies of the snippets with an added "is_sponsor" field.

    A snippet counts as sponsor when its middle lies inside a sponsor segment.
    The middle (instead of "any overlap") avoids labelling a snippet as sponsor
    when only its last half second touches the segment.
    """
    labelled_snippets = []
    for snippet in snippets:
        middle = snippet["start"] + snippet["duration"] / 2
        labelled_snippet = dict(snippet)
        labelled_snippet["is_sponsor"] = is_inside_any_segment(middle, sponsor_segments)
        labelled_snippets.append(labelled_snippet)
    return labelled_snippets


def skip_reason_applies(reason, target_language):
    """Decide whether one skip-file line still rules out the video for target_language.

    reason is None for old lines that contain only the ID.
    """
    if reason is None:
        # Written before reasons existed, by English-only runs. We don't know
        # why they were skipped, so a German run gives them another chance.
        return target_language == "en"
    if reason == "not-found":
        # Deleted or private: true for every language.
        return True
    if reason.startswith("other:"):
        video_language = reason[len("other:"):]
        # "other:de" was written by an English run and is exactly what a German run wants.
        return classify_language(video_language, target_language) != "match"
    if reason.startswith("transcript-"):
        # "transcript-de:NoTranscriptFound": only that language had no transcript.
        reason_language = reason[len("transcript-"):].split(":")[0]
        return reason_language == target_language
    if reason.startswith("transcript:"):
        # Older format without language, written by English-only runs.
        return target_language == "en"
    # Unknown reason: skipping is the safe choice (no wasted YouTube request).
    return True


def read_skipped_ids(file_path, target_language):
    """Return the IDs in the skip file that are still ruled out for target_language.

    A line is "<video_id> <reason>"; older lines contain just the ID. The same
    ID can appear on several lines (e.g. first "other:de" from an English run,
    later "transcript-de:..." from a German run). One applying line is enough.
    """
    if not file_path.exists():
        return set()
    ids = set()
    for line in file_path.read_text().splitlines():
        words = line.split()
        if len(words) == 0:
            continue
        video_id = words[0]
        reason = None
        if len(words) > 1:
            reason = words[1]
        if skip_reason_applies(reason, target_language):
            ids.add(video_id)
    return ids


def saved_video_ids(folder):
    ids = set()
    for json_file in folder.glob("*.json"):
        # ".stem" is the file name without the ".json" extension.
        ids.add(json_file.stem)
    return ids


def all_saved_video_ids():
    """IDs saved for training OR evaluation.

    A video must never be in both: an evaluation video that was also trained
    on would make the evaluation numbers too optimistic.
    """
    ids = saved_video_ids(VIDEOS_DIR)
    if EVAL_DIR.exists():
        for language_dir in EVAL_DIR.iterdir():
            if language_dir.is_dir():
                ids.update(saved_video_ids(language_dir))
    browser_train_dir = EVAL_DIR.parent / "browser_train"
    if browser_train_dir.exists():
        for language_dir in browser_train_dir.iterdir():
            if language_dir.is_dir():
                ids.update(saved_video_ids(language_dir))
    return ids


def find_videos_in_several_folders():
    """Return [(video_id, [folder names])] for every ID saved in more than one folder.

    Folders: data/videos/ and each data/eval/<name>/. all_saved_video_ids()
    prevents new overlaps; this check finds overlaps that already exist
    (e.g. a file copied by hand), because they would make evaluation and
    threshold calibration look better than they are.
    """
    # folder name -> set of IDs in that folder
    ids_by_folder = {"videos": saved_video_ids(VIDEOS_DIR)}
    if EVAL_DIR.exists():
        # sorted() so the folder names in the result always come in the same order.
        for eval_folder in sorted(EVAL_DIR.iterdir()):
            if eval_folder.is_dir():
                ids_by_folder["eval/" + eval_folder.name] = saved_video_ids(eval_folder)

    # video ID -> list of folder names it was found in
    folders_by_id = {}
    for folder_name, ids in ids_by_folder.items():
        for video_id in ids:
            # setdefault returns the existing list, or stores and returns a new empty one.
            folders_by_id.setdefault(video_id, []).append(folder_name)

    overlaps = []
    for video_id in sorted(folders_by_id):
        folder_names = folders_by_id[video_id]
        if len(folder_names) > 1:
            overlaps.append((video_id, folder_names))
    return overlaps


def remember_skipped_video(video_id, reason):
    with open(SKIPPED_IDS_FILE, "a") as file:
        file.write(video_id + " " + reason + "\n")


def save_video(output_dir, video_id, language, sponsor_segments, labelled_snippets):
    data = {
        "video_id": video_id,
        "language": language,
        "sponsor_segments": sponsor_segments,
        "snippets": labelled_snippets,
    }
    output_path = output_dir / (video_id + ".json")
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def video_ids_file_for(output_dir):
    # The training list stays where it always was; every other folder keeps
    # its own list next to its videos.
    if output_dir.resolve() == VIDEOS_DIR.resolve():
        return VIDEO_IDS_FILE
    return output_dir / "video_ids.txt"


def write_video_ids_file(output_dir):
    sorted_ids = sorted(saved_video_ids(output_dir))
    video_ids_file_for(output_dir).write_text("\n".join(sorted_ids) + "\n")


def collect(target_count, seed, delay_seconds, language, output_dir):
    # Checked before any network request: collecting more data on top of an
    # existing overlap would only hide the problem.
    overlaps = find_videos_in_several_folders()
    if len(overlaps) > 0:
        print("These videos are saved in more than one folder (training/evaluation must not overlap):")
        for video_id, folder_names in overlaps:
            print("  " + video_id + ": " + ", ".join(folder_names))
        print("Remove each video from all but one folder, then run again. Stopping.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # Own generator with a fixed seed: same prefixes in the same order on every run.
    random_generator = random.Random(seed)
    # done_ids counts towards the target; taken_ids are never requested again.
    done_ids = saved_video_ids(output_dir)
    taken_ids = all_saved_video_ids()
    skipped_ids = read_skipped_ids(SKIPPED_IDS_FILE, language)
    print("Language:", language, "- folder:", output_dir)
    print("Already saved here:", len(done_ids), "videos. Target:", target_count)

    api_key = get_youtube_api_key()
    if api_key is None:
        if language != "en":
            # Only a few percent of SponsorBlock videos are not English. Without the
            # pre-check almost every transcript request would be wasted, and that many
            # requests get the IP blocked quickly.
            print("Collecting '" + language + "' needs YOUTUBE_API_KEY (see .env.example). Stopping.")
            return
        print("No YOUTUBE_API_KEY found - language pre-check is off.")

    while len(done_ids) < target_count:
        hash_prefix = random_hash_prefix(random_generator)
        candidates = fetch_sponsorblock_videos(hash_prefix)
        print("Prefix", hash_prefix, "->", len(candidates), "videos")

        # First collect the candidates that are still open, so the language
        # check can ask about all of them in as few API calls as possible.
        sponsor_segments_by_id = {}
        for candidate in candidates:
            video_id = candidate["videoID"]
            if video_id in taken_ids or video_id in skipped_ids:
                continue
            sponsor_segments = filter_sponsor_segments(candidate["segments"])
            if len(sponsor_segments) == 0:
                continue
            sponsor_segments_by_id[video_id] = sponsor_segments

        open_ids = list(sponsor_segments_by_id.keys())
        if api_key is not None and len(open_ids) > 0:
            try:
                open_ids, language_skipped_ids, counts = filter_by_language(open_ids, api_key, language)
            except YouTubeApiError as error:
                # Stop instead of silently continuing without the filter: that
                # would bring back the wasted transcript requests and the IP block.
                print("YouTube Data API error:", error)
                print("Check YOUTUBE_API_KEY in .env (or the daily quota). Stopping.")
                write_video_ids_file(output_dir)
                return
            print(
                "  language check:",
                counts["match"], language + ",",
                counts["unknown"], "unknown,",
                counts["other"], "other,",
                counts["not found"], "not found",
            )
            # "for a, b in ..." unpacks each (video_id, reason) tuple into two variables.
            for video_id, reason in language_skipped_ids:
                remember_skipped_video(video_id, reason)
                skipped_ids.add(video_id)

        for video_id in open_ids:
            if len(done_ids) >= target_count:
                break
            sponsor_segments = sponsor_segments_by_id[video_id]

            # Pause before every YouTube request: too many in a row get the IP blocked.
            time.sleep(delay_seconds)
            try:
                fetched = transcript.fetch_transcript(video_id, languages=LANGUAGE_CODES[language])
            except transcript.TranscriptBlockedError:
                # Continuing would only make the block longer. Saved videos are kept,
                # so the same command can simply be started again later (or tomorrow).
                print("YouTube is blocking requests from this IP. Stopping.")
                print("Saved so far:", len(done_ids), "/", target_count, "- run the same command again later.")
                write_video_ids_file(output_dir)
                return
            except (transcript.TranscriptUnavailableError, CouldNotRetrieveTranscript) as error:
                # No transcript in this language, age restriction, unplayable video, ...
                print("  skip", video_id, "-", type(error).__name__)
                remember_skipped_video(video_id, "transcript-" + language + ":" + type(error).__name__)
                skipped_ids.add(video_id)
                continue

            labelled_snippets = label_snippets(fetched["snippets"], sponsor_segments)
            save_video(output_dir, video_id, fetched["language"], sponsor_segments, labelled_snippets)
            done_ids.add(video_id)
            taken_ids.add(video_id)
            print("  saved", video_id, "(" + str(len(done_ids)) + "/" + str(target_count) + ")")

    write_video_ids_file(output_dir)
    print("Done.", len(done_ids), "videos in", output_dir)


def main():
    # argparse turns command line options like "--count 5" into Python values.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # choices: argparse itself rejects any other value with a clear message.
    parser.add_argument("--language", choices=sorted(LANGUAGE_CODES), default="en", help="transcript language to collect")
    # type=Path turns the text into a Path object. Relative paths are taken from
    # the folder the script is started in (backend/).
    parser.add_argument("--output-dir", type=Path, default=VIDEOS_DIR, help="folder for the video files")
    parser.add_argument("--count", type=int, default=150, help="number of videos to have in the output folder")
    parser.add_argument("--seed", type=int, default=42, help="seed for the random prefixes")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between YouTube requests")
    arguments = parser.parse_args()
    # argparse turns "--output-dir" into the attribute name output_dir.
    collect(arguments.count, arguments.seed, arguments.delay, arguments.language, arguments.output_dir)


# Only runs when started as a script, not when tests import this file.
if __name__ == "__main__":
    main()
