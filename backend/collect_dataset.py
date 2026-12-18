"""Collect a training dataset: English transcripts labelled with SponsorBlock sponsor times.

Usage (from the backend/ folder):
    python collect_dataset.py --count 5

Each video is saved as data/videos/{video_id}.json. The script can be stopped and
started again at any time: videos that are already saved (or were already rejected)
are not requested again.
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

# English only: TF-IDF learns words, and with ~150 videos mixed languages would
# split the few examples per word. "en-US"/"en-GB" are used by some manual captions.
ENGLISH_LANGUAGES = ["en", "en-US", "en-GB"]

DATA_DIR = Path(__file__).parent / "data"
VIDEOS_DIR = DATA_DIR / "videos"
# Committed to git, so the dataset can be rebuilt without the transcripts themselves.
VIDEO_IDS_FILE = DATA_DIR / "video_ids.txt"
# Videos without an English transcript. Remembered so a restart does not ask YouTube again.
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


def classify_language(language):
    """Return "english", "unknown" (no language set) or "other"."""
    if not language:
        return "unknown"
    if language.lower().startswith("en"):
        return "english"
    return "other"


def filter_by_language(video_ids, api_key):
    """Return (ids_to_keep, ids_to_skip, counts).

    Kept: English or no language set (the transcript request decides those).
    Skipped: another language, or not returned by the API (deleted/private).
    ids_to_skip holds (video_id, reason) tuples, e.g. ("abc123", "other:de").
    """
    ids_to_keep = []
    ids_to_skip = []
    counts = {"english": 0, "unknown": 0, "other": 0, "not found": 0}

    for batch in split_into_batches(video_ids, YOUTUBE_BATCH_SIZE):
        languages = fetch_video_languages(batch, api_key)
        for video_id in batch:
            if video_id not in languages:
                counts["not found"] += 1
                ids_to_skip.append((video_id, "not-found"))
                continue
            language = languages[video_id]
            category = classify_language(language)
            counts[category] += 1
            if category == "other":
                ids_to_skip.append((video_id, "other:" + language))
            else:
                ids_to_keep.append(video_id)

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


def read_skipped_ids(file_path):
    """Return the set of video IDs in the skip file.

    A line is "<video_id> <reason>". Only the first word is used, so older lines
    that contain just the ID (written before reasons existed) still count.
    """
    if not file_path.exists():
        return set()
    ids = set()
    for line in file_path.read_text().splitlines():
        words = line.split()
        if len(words) > 0:
            ids.add(words[0])
    return ids


def saved_video_ids():
    ids = set()
    for json_file in VIDEOS_DIR.glob("*.json"):
        # ".stem" is the file name without the ".json" extension.
        ids.add(json_file.stem)
    return ids


def remember_skipped_video(video_id, reason):
    # The reason is only for humans reading the file; read_skipped_ids ignores it.
    with open(SKIPPED_IDS_FILE, "a") as file:
        file.write(video_id + " " + reason + "\n")


def save_video(video_id, sponsor_segments, labelled_snippets):
    data = {
        "video_id": video_id,
        "sponsor_segments": sponsor_segments,
        "snippets": labelled_snippets,
    }
    output_path = VIDEOS_DIR / (video_id + ".json")
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def write_video_ids_file():
    sorted_ids = sorted(saved_video_ids())
    VIDEO_IDS_FILE.write_text("\n".join(sorted_ids) + "\n")


def collect(target_count, seed, delay_seconds):
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    # Own generator with a fixed seed: same prefixes in the same order on every run.
    random_generator = random.Random(seed)
    done_ids = saved_video_ids()
    skipped_ids = read_skipped_ids(SKIPPED_IDS_FILE)
    print("Already saved:", len(done_ids), "videos. Target:", target_count)

    api_key = get_youtube_api_key()
    if api_key is None:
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
            if video_id in done_ids or video_id in skipped_ids:
                continue
            sponsor_segments = filter_sponsor_segments(candidate["segments"])
            if len(sponsor_segments) == 0:
                continue
            sponsor_segments_by_id[video_id] = sponsor_segments

        open_ids = list(sponsor_segments_by_id.keys())
        if api_key is not None and len(open_ids) > 0:
            try:
                open_ids, language_skipped_ids, counts = filter_by_language(open_ids, api_key)
            except YouTubeApiError as error:
                # Stop instead of silently continuing without the filter: that
                # would bring back the wasted transcript requests and the IP block.
                print("YouTube Data API error:", error)
                print("Check YOUTUBE_API_KEY in .env (or the daily quota). Stopping.")
                write_video_ids_file()
                return
            print(
                "  language check:",
                counts["english"], "english,",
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
                fetched = transcript.fetch_transcript(video_id, languages=ENGLISH_LANGUAGES)
            except transcript.TranscriptBlockedError:
                # Continuing would only make the block longer. Saved videos are kept.
                print("YouTube is blocking requests from this IP. Stopping; try again later.")
                write_video_ids_file()
                return
            except (transcript.TranscriptUnavailableError, CouldNotRetrieveTranscript) as error:
                # No English transcript, age restriction, unplayable video, ...
                print("  skip", video_id, "-", type(error).__name__)
                remember_skipped_video(video_id, "transcript:" + type(error).__name__)
                skipped_ids.add(video_id)
                continue

            labelled_snippets = label_snippets(fetched["snippets"], sponsor_segments)
            save_video(video_id, sponsor_segments, labelled_snippets)
            done_ids.add(video_id)
            print("  saved", video_id, "(" + str(len(done_ids)) + "/" + str(target_count) + ")")

    write_video_ids_file()
    print("Done.", len(done_ids), "videos in", VIDEOS_DIR)


def main():
    # argparse turns command line options like "--count 5" into Python values.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=150, help="number of videos to collect")
    parser.add_argument("--seed", type=int, default=42, help="seed for the random prefixes")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between YouTube requests")
    arguments = parser.parse_args()
    collect(arguments.count, arguments.seed, arguments.delay)


# Only runs when started as a script, not when tests import this file.
if __name__ == "__main__":
    main()
