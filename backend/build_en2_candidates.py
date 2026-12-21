"""Find candidate videos for the new English test set data/eval/live_test_en2.

Usage (from backend/):
    python build_en2_candidates.py [--early 14] [--other 46] [--out data/live_test_en2_candidates.json]

Rules (why: the old live_test is used up for English, the new set must be independent):
  - English (ScriptSmith metadata language "en..."), public, not live, 4-40 minutes.
  - The CHANNEL appears in no data folder (training, calibration or test) and not in
    tools/live_channels.json. Videos of data folders without channel info are resolved
    through the YouTube Data API (videos.list, 50 IDs per call; no watch page is opened).
  - At most one video per channel, so 30 videos come from 30 channels.
  - A SponsorBlock "sponsor" segment >= 10 s (public SponsorBlock API, not YouTube).
  - "early" = a sponsor segment starting in the first 30 s; listed first so the
    collector picks enough of them (target: >= 5 in the final 30).
Writes the candidate list in the format tools/collect_live_set.js collect expects.
"""

import argparse
import glob
import json
import random
from pathlib import Path
import time
import urllib.parse
import urllib.request

import collect_dataset
import enrich_metadata

BACKEND_DIR = Path(__file__).parent
DATA_DIR = BACKEND_DIR / "data"
CHANNELS_PATH = BACKEND_DIR.parent / "tools" / "live_channels.json"
METADATA_GLOB = str(DATA_DIR / "external" / "scriptsmith" / "video_metadata" / "*.parquet")
EARLY_SPONSOR_SECONDS = 30.0
MIN_DURATION_SECONDS = 240
MAX_DURATION_SECONDS = 2400
MIN_VIEWS = 20000
SAMPLE_SEED = 2026


def videos_in_data_folders():
    """Return {video_id: (channel_id or None, channel name or None)} for every saved video."""
    found = {}
    for json_file in DATA_DIR.rglob("*.json"):
        if "scriptsmith" in json_file.parts or len(json_file.name) != 16:
            continue
        try:
            record = json.loads(json_file.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        video_id = record.get("video_id") or json_file.stem
        found[video_id] = (record.get("channel_id"), record.get("channel"))
    # ID lists (video_ids.txt) also count, even when the JSON is not downloaded.
    for txt_file in DATA_DIR.rglob("*.txt"):
        for line in txt_file.read_text(encoding="utf-8").splitlines():
            token = line.strip().split(" ")[0] if line.strip() else ""
            if len(token) == 11 and token not in found:
                found[token] = (None, None)
    return found


def resolve_channels_via_api(video_ids, api_key):
    """Return {video_id: (channel_id, channel_title)} via YouTube Data API v3 (snippet only)."""
    resolved = {}
    for batch in collect_dataset.split_into_batches(list(video_ids), collect_dataset.YOUTUBE_BATCH_SIZE):
        query = urllib.parse.urlencode({"part": "snippet", "id": ",".join(batch), "key": api_key})
        request = urllib.request.Request(
            collect_dataset.YOUTUBE_VIDEOS_URL + "?" + query, headers={"User-Agent": collect_dataset.USER_AGENT}
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read())
        for item in data.get("items", []):
            snippet = item.get("snippet", {})
            resolved[item["id"]] = (snippet.get("channelId"), snippet.get("channelTitle"))
    return resolved


def used_channels(api_key):
    """Channel IDs and lower-case names of every video in any data folder (plus tools/live_channels.json)."""
    import pyarrow.parquet

    known = videos_in_data_folders()
    channel_ids = set()
    channel_names = set()
    for channel_id, channel_name in known.values():
        if channel_id:
            channel_ids.add(channel_id)
        if channel_name:
            channel_names.add(channel_name.strip().lower())

    unresolved = set()
    for video_id, (channel_id, channel_name) in known.items():
        if not channel_id and not channel_name:
            unresolved.add(video_id)
    for parquet_file in sorted(glob.glob(METADATA_GLOB)):
        table = pyarrow.parquet.read_table(parquet_file, columns=["id", "channel", "channel_id"])
        for row in table.to_pylist():
            if row["id"] in known:
                unresolved.discard(row["id"])
                if row["channel_id"]:
                    channel_ids.add(row["channel_id"])
                if row["channel"]:
                    channel_names.add(row["channel"].strip().lower())

    if len(unresolved) > 0:
        if api_key is None:
            raise SystemExit(str(len(unresolved)) + " videos without channel info and no YOUTUBE_API_KEY: cannot check channels.")
        resolved = resolve_channels_via_api(sorted(unresolved), api_key)
        for channel_id, channel_title in resolved.values():
            if channel_id:
                channel_ids.add(channel_id)
            if channel_title:
                channel_names.add(channel_title.strip().lower())
        missing = unresolved - set(resolved.keys())
        print("Resolved", len(resolved), "of", len(unresolved), "videos without channel info via Data API;",
              len(missing), "deleted/private (their channels cannot be checked)")

    for channel in json.loads(CHANNELS_PATH.read_text(encoding="utf-8"))["channels"]:
        channel_ids.add(channel["id"])
        channel_names.add(channel["name"].strip().lower())
    return set(known.keys()), channel_ids, channel_names


def english_candidates_one_per_channel(known_ids, channel_ids, channel_names):
    """One random eligible English metadata row per unused channel."""
    import pyarrow.parquet

    by_channel = {}
    columns = ["id", "channel", "channel_id", "language", "duration", "view_count", "availability", "live_status"]
    for parquet_file in sorted(glob.glob(METADATA_GLOB)):
        table = pyarrow.parquet.read_table(parquet_file, columns=columns)
        for row in table.to_pylist():
            language = (row["language"] or "").lower()
            if not language.startswith("en"):
                continue
            if row["id"] in known_ids or not row["channel_id"]:
                continue
            if row["channel_id"] in channel_ids or (row["channel"] or "").strip().lower() in channel_names:
                continue
            if row["availability"] not in (None, "public") or row["live_status"] not in (None, "not_live"):
                continue
            duration = row["duration"] or 0
            if duration < MIN_DURATION_SECONDS or duration > MAX_DURATION_SECONDS:
                continue
            if (row["view_count"] or 0) < MIN_VIEWS:
                continue
            by_channel.setdefault(row["channel_id"], []).append(row)

    rng = random.Random(SAMPLE_SEED)
    picks = []
    for channel_id in sorted(by_channel):
        picks.append(rng.choice(by_channel[channel_id]))
    rng.shuffle(picks)
    return picks


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--early", type=int, default=14, help="candidates with a sponsor in the first 30 s")
    parser.add_argument("--other", type=int, default=46, help="other candidates")
    parser.add_argument("--max-checks", type=int, default=2500, help="max SponsorBlock lookups")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "live_test_en2_candidates.json")
    args = parser.parse_args()

    known_ids, channel_ids, channel_names = used_channels(collect_dataset.get_youtube_api_key())
    print("Used channels:", len(channel_ids), "ids,", len(channel_names), "names")
    rows = english_candidates_one_per_channel(known_ids, channel_ids, channel_names)
    print("Eligible unused English channels:", len(rows))

    early = []
    other = []
    checks = 0
    for row in rows:
        if (len(early) >= args.early and len(other) >= args.other) or checks >= args.max_checks:
            break
        checks += 1
        try:
            by_category = enrich_metadata.fetch_sponsorblock_categories(row["id"])
        except Exception as error:
            print("  SponsorBlock error", row["id"], error)
            time.sleep(2)
            continue
        time.sleep(0.15)
        sponsors = by_category["sponsor"]
        if len(sponsors) == 0:
            continue
        candidate = {
            "video_id": row["id"],
            "channel": row["channel"],
            "channel_id": row["channel_id"],
            "channel_language": "en",
            "sponsor_segments": sponsors,
            "segments_by_category": by_category,
        }
        is_early = sponsors[0]["start"] < EARLY_SPONSOR_SECONDS
        if is_early and len(early) < args.early:
            early.append(candidate)
        elif not is_early and len(other) < args.other:
            other.append(candidate)
        if checks % 100 == 0:
            print("  checked", checks, "| early", len(early), "| other", len(other), flush=True)

    candidates = early + other
    args.out.write_text(json.dumps(candidates, indent=2) + "\n", encoding="utf-8")
    print("Checked", checks, "videos; wrote", len(early), "early +", len(other), "other candidates to", args.out)


if __name__ == "__main__":
    main()
