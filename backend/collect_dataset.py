"""Collect a training dataset: English transcripts labelled with SponsorBlock sponsor times.

Usage (from the backend/ folder):
    python collect_dataset.py --count 5

Each video is saved as data/videos/{video_id}.json. The script can be stopped and
started again at any time: videos that are already saved (or were already rejected)
are not requested again.
"""

import argparse
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from youtube_transcript_api import CouldNotRetrieveTranscript, RequestBlocked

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


def read_id_set(file_path):
    if not file_path.exists():
        return set()
    ids = set()
    for line in file_path.read_text().splitlines():
        if line.strip() != "":
            ids.add(line.strip())
    return ids


def saved_video_ids():
    ids = set()
    for json_file in VIDEOS_DIR.glob("*.json"):
        # ".stem" is the file name without the ".json" extension.
        ids.add(json_file.stem)
    return ids


def remember_skipped_video(video_id):
    with open(SKIPPED_IDS_FILE, "a") as file:
        file.write(video_id + "\n")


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
    skipped_ids = read_id_set(SKIPPED_IDS_FILE)
    print("Already saved:", len(done_ids), "videos. Target:", target_count)

    while len(done_ids) < target_count:
        hash_prefix = random_hash_prefix(random_generator)
        candidates = fetch_sponsorblock_videos(hash_prefix)
        print("Prefix", hash_prefix, "->", len(candidates), "videos")

        for candidate in candidates:
            if len(done_ids) >= target_count:
                break

            video_id = candidate["videoID"]
            if video_id in done_ids or video_id in skipped_ids:
                continue

            sponsor_segments = filter_sponsor_segments(candidate["segments"])
            if len(sponsor_segments) == 0:
                continue

            # Pause before every YouTube request: too many in a row get the IP blocked.
            time.sleep(delay_seconds)
            try:
                snippets = transcript.fetch_transcript(video_id, languages=ENGLISH_LANGUAGES)
            except RequestBlocked:
                # Continuing would only make the block longer. Saved videos are kept.
                print("YouTube is blocking requests from this IP. Stopping; try again later.")
                write_video_ids_file()
                return
            except (transcript.TranscriptUnavailableError, CouldNotRetrieveTranscript) as error:
                # No English transcript, age restriction, unplayable video, ...
                print("  skip", video_id, "-", type(error).__name__)
                remember_skipped_video(video_id)
                skipped_ids.add(video_id)
                continue

            labelled_snippets = label_snippets(snippets, sponsor_segments)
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
