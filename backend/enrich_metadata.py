"""Enrich saved video JSON files with SponsorBlock categories and YouTube chapters.

Usage (from backend/):
    python enrich_metadata.py --dir data/eval/live
    python enrich_metadata.py --dir data/external/videos_en --delay 0.08 --workers 4
    python enrich_metadata.py --dir data/videos

Populates:
  - segments_by_category: {"sponsor", "selfpromo", "interaction", "intro", "outro"}
    from the public SponsorBlock API (sponsor.ajay.app; NOT YouTube).
  - chapters: [{"title": str, "start": float, "end": float}, ...]
  - video_duration: float (seconds)
    First from local ScriptSmith video_metadata/*.parquet (no network), and for
    remaining videos optionally via YouTube Data API v3 videos.list (50 IDs per
    call, parsing description chapters; never opens YouTube watch pages and
    never prints YOUTUBE_API_KEY).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import collect_dataset

SPONSORBLOCK_VIDEO_URL = "https://sponsor.ajay.app/api/skipSegments"
SPONSORBLOCK_CATEGORIES = ["sponsor", "selfpromo", "interaction", "intro", "outro"]
SCRIPTSMITH_METADATA_DIR = Path(__file__).parent / "data" / "external" / "scriptsmith" / "video_metadata"
ISO_DURATION_PATTERN = re.compile(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$")
TIMESTAMP_PATTERN = re.compile(r"(?:^|[\s(\[\-–—|])(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?=$|[\s)\]\-–—|:])")
MIN_SPONSOR_SECONDS = 10.0


def parse_iso8601_duration(duration_text):
    """Parse YouTube ISO-8601 duration like 'PT15M44S' into seconds, or None."""
    if not isinstance(duration_text, str):
        return None
    match = ISO_DURATION_PATTERN.match(duration_text.strip())
    if match is None:
        return None
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)
    total = float(hours * 3600 + minutes * 60 + seconds)
    return total if total > 0 else None


def parse_chapters_from_description(description, duration_seconds):
    """Parse YouTube description timestamps ('0:00 Intro') into [{title, start, end}].

    Same rules as parseChaptersFromDescription() in extension/page_bridge.js.
    """
    if not isinstance(description, str) or not description or not duration_seconds or duration_seconds <= 0:
        return []
    raw = []
    for raw_line in description.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = TIMESTAMP_PATTERN.search(line)
        if match is None:
            continue
        if match.start() > 12 and match.end() < len(line) - 3:
            continue
        hours = int(match.group(1) or 0)
        minutes = int(match.group(2))
        seconds = int(match.group(3))
        if minutes >= 60 or seconds >= 60:
            continue
        start_seconds = float(hours * 3600 + minutes * 60 + seconds)
        raw_title = (line[: match.start()] + " " + line[match.end() :]).strip()
        title = raw_title.strip(" \t-–—:|()[]•·")
        if title:
            raw.append((start_seconds, title))

    if len(raw) < 3 or raw[0][0] != 0.0:
        return []
    for index in range(1, len(raw)):
        if raw[index][0] <= raw[index - 1][0]:
            return []
    if raw[-1][0] >= float(duration_seconds):
        return []

    chapters = []
    for index in range(len(raw)):
        start_seconds, title = raw[index]
        if index + 1 < len(raw):
            end_seconds = raw[index + 1][0]
        else:
            end_seconds = float(duration_seconds)
        chapters.append({"title": title, "start": start_seconds, "end": end_seconds})
    return chapters


def normalize_scriptsmith_chapters(chapters_json):
    """Convert ScriptSmith chapters_json [{start_time, end_time, title}] to [{title, start, end}]."""
    if not chapters_json or chapters_json in ("null", "[]"):
        return []
    raw_items = json.loads(chapters_json) if isinstance(chapters_json, str) else chapters_json
    if not isinstance(raw_items, list):
        return []
    chapters = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        start = item.get("start_time")
        end = item.get("end_time")
        if not title or start is None or end is None:
            continue
        start_float = float(start)
        end_float = float(end)
        if end_float > start_float:
            chapters.append({"title": title, "start": start_float, "end": end_float})
    chapters.sort(key=lambda chapter: chapter["start"])
    return chapters


def load_scriptsmith_metadata_for_ids(target_ids, metadata_dir=SCRIPTSMITH_METADATA_DIR):
    """Return {video_id: {'chapters': [...], 'video_duration': float|None}} from local parquet."""
    results = {}
    if len(target_ids) == 0 or not metadata_dir.is_dir():
        return results
    import pyarrow.parquet

    for parquet_file in sorted(metadata_dir.glob("*.parquet")):
        table = pyarrow.parquet.read_table(parquet_file, columns=["id", "duration", "chapters_json"])
        ids = table.column("id").to_pylist()
        durations = table.column("duration").to_pylist()
        chapters_col = table.column("chapters_json").to_pylist()
        for index in range(len(ids)):
            video_id = ids[index]
            if video_id not in target_ids:
                continue
            duration_val = durations[index]
            video_duration = float(duration_val) if duration_val is not None and float(duration_val) > 0 else None
            chapters = normalize_scriptsmith_chapters(chapters_col[index])
            results[video_id] = {"chapters": chapters, "video_duration": video_duration}
            if len(results) == len(target_ids):
                return results
    return results


def fetch_youtube_api_chapters_and_durations(video_ids, api_key):
    """Fetch descriptions and durations via YouTube Data API v3 in batches of 50."""
    results = {}
    if not api_key or len(video_ids) == 0:
        return results
    for batch in collect_dataset.split_into_batches(list(video_ids), collect_dataset.YOUTUBE_BATCH_SIZE):
        query = urllib.parse.urlencode(
            {"part": "snippet,contentDetails", "id": ",".join(batch), "key": api_key}
        )
        request = urllib.request.Request(
            collect_dataset.YOUTUBE_VIDEOS_URL + "?" + query,
            headers={"User-Agent": collect_dataset.USER_AGENT},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise collect_dataset.YouTubeApiError(collect_dataset.read_api_error_message(error)) from None

        for item in data.get("items", []):
            video_id = item.get("id")
            if not video_id:
                continue
            duration = parse_iso8601_duration(item.get("contentDetails", {}).get("duration"))
            description = item.get("snippet", {}).get("description", "")
            chapters = parse_chapters_from_description(description, duration)
            results[video_id] = {"chapters": chapters, "video_duration": duration}
    return results


def segments_by_category_from_api(api_segments):
    """Filter raw SponsorBlock segments into {category: [{start, end}]}."""
    by_category = {}
    for category in SPONSORBLOCK_CATEGORIES:
        by_category[category] = []
    if not isinstance(api_segments, list):
        return by_category
    for item in api_segments:
        if not isinstance(item, dict):
            continue
        category = item.get("category")
        if category not in by_category:
            continue
        action_type = item.get("actionType")
        if action_type and action_type != "skip":
            continue
        votes = item.get("votes")
        if isinstance(votes, (int, float)) and votes < 0:
            continue
        segment = item.get("segment")
        if not isinstance(segment, list) or len(segment) < 2:
            continue
        start = float(segment[0])
        end = float(segment[1])
        if end <= start:
            continue
        if category == "sponsor" and end - start < MIN_SPONSOR_SECONDS:
            continue
        by_category[category].append({"start": start, "end": end})
    for category in SPONSORBLOCK_CATEGORIES:
        by_category[category].sort(key=lambda seg: seg["start"])
    return by_category


def fetch_sponsorblock_categories(video_id):
    """Fetch all 5 SponsorBlock categories for one video from sponsor.ajay.app."""
    query = urllib.parse.urlencode(
        {"videoID": video_id, "categories": json.dumps(SPONSORBLOCK_CATEGORIES)}
    )
    request = urllib.request.Request(
        SPONSORBLOCK_VIDEO_URL + "?" + query,
        headers={"User-Agent": collect_dataset.USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return segments_by_category_from_api(json.loads(response.read()))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return segments_by_category_from_api([])
        raise


def enrich_directory(target_dir, delay_seconds=0.1, workers=1, use_youtube_api=True, skip_sponsorblock=False):
    """Enrich every *.json video file in target_dir in place."""
    json_files = sorted(target_dir.glob("*.json"))
    if len(json_files) == 0:
        print("No JSON files in", target_dir)
        return

    records = {}
    need_chapters = set()
    need_sb = []
    for json_file in json_files:
        data = json.loads(json_file.read_text(encoding="utf-8"))
        video_id = data.get("video_id") or json_file.stem
        records[video_id] = (json_file, data)
        if "chapters" not in data or data.get("video_duration") is None:
            need_chapters.add(video_id)
        if not skip_sponsorblock and "segments_by_category" not in data:
            need_sb.append(video_id)

    print(
        f"{target_dir}: {len(json_files)} files | need chapters/duration: {len(need_chapters)} | need SB categories: {len(need_sb)}"
    )

    # 1. Chapters & duration from local ScriptSmith parquet first (zero network).
    meta_by_id = load_scriptsmith_metadata_for_ids(need_chapters)
    remaining_for_api = need_chapters - set(meta_by_id.keys())
    if use_youtube_api and len(remaining_for_api) > 0:
        api_key = collect_dataset.get_youtube_api_key()
        if api_key is not None:
            try:
                api_meta = fetch_youtube_api_chapters_and_durations(sorted(remaining_for_api), api_key)
                meta_by_id.update(api_meta)
            except collect_dataset.YouTubeApiError as error:
                print("YouTube Data API warning (skipping API chapters):", error)

    updated_chapters = 0
    for video_id in need_chapters:
        json_file, data = records[video_id]
        meta = meta_by_id.get(video_id)
        if meta is not None:
            if "chapters" not in data:
                data["chapters"] = meta["chapters"]
            if data.get("video_duration") is None and meta["video_duration"] is not None:
                data["video_duration"] = meta["video_duration"]
        else:
            if "chapters" not in data:
                data["chapters"] = []
        json_file.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        updated_chapters += 1
    if updated_chapters > 0:
        print(f"  updated chapters/duration on {updated_chapters} files ({len(meta_by_id)} matched metadata)")

    # 2. SponsorBlock categories (public SponsorBlock API, NOT YouTube).
    if len(need_sb) == 0:
        return

    def fetch_one(vid):
        if delay_seconds > 0:
            time.sleep(delay_seconds)
        try:
            return vid, fetch_sponsorblock_categories(vid), None
        except Exception as exc:
            return vid, None, str(exc)

    completed = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [executor.submit(fetch_one, vid) for vid in need_sb]
        for future in as_completed(futures):
            vid, by_cat, err = future.result()
            completed += 1
            if err is not None or by_cat is None:
                errors += 1
            else:
                json_file, data = records[vid]
                # Keep original sponsor_segments untouched; store all categories in segments_by_category.
                if len(by_cat["sponsor"]) == 0 and len(data.get("sponsor_segments", [])) > 0:
                    by_cat["sponsor"] = data["sponsor_segments"]
                data["segments_by_category"] = by_cat
                json_file.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            if completed % 200 == 0 or completed == len(need_sb):
                print(f"  SponsorBlock enriched {completed}/{len(need_sb)} (errors: {errors})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, required=True, help="directory of <video_id>.json files to enrich")
    parser.add_argument("--delay", type=float, default=0.12, help="delay in seconds per SponsorBlock request")
    parser.add_argument("--workers", type=int, default=1, help="concurrent workers for SponsorBlock API")
    parser.add_argument("--no-youtube-api", action="store_true", help="skip YouTube Data API v3 chapter lookup")
    parser.add_argument("--skip-sponsorblock", action="store_true", help="skip SponsorBlock category lookup")
    args = parser.parse_args()
    enrich_directory(
        args.dir,
        delay_seconds=args.delay,
        workers=args.workers,
        use_youtube_api=not args.no_youtube_api,
        skip_sponsorblock=args.skip_sponsorblock,
    )


if __name__ == "__main__":
    main()
