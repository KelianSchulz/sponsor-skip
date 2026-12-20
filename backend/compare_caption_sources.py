"""Measure how browser captions differ from the training data (data shift).

Usage (from the backend/ folder):
    python compare_caption_sources.py

Part 1 – statistics per data set: snippet duration, words per snippet, punctuation,
upper case, overlapping snippets. Training/eval data came from youtube-transcript-api
(Python), the live set (data/eval/live, tools/collect_live_set.js) from the
extension's own path in Chrome.

Part 2 – same video, both sources: for videos in data/live_reference (collected
through the browser although they are in the training/eval data) every browser
snippet is matched to the training snippet with the most similar text, and the
start difference is measured. A constant difference would be a time shift.
"""

import json
import re
import statistics
from difflib import SequenceMatcher
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
SETS = [
    ("train own (en)", DATA_DIR / "videos"),
    ("external (en, first 200)", DATA_DIR / "external" / "videos_en"),
    ("de_calib", DATA_DIR / "eval" / "de_calib"),
    ("de_ext", DATA_DIR / "eval" / "de_ext"),
    ("live", DATA_DIR / "eval" / "live"),
]
EXTERNAL_LIMIT = 200
SENTENCE_PUNCTUATION = re.compile(r"[.,!?;:]")
WORD = re.compile(r"\w+")


def load_videos(folder, limit=None):
    videos = []
    if not folder.is_dir():
        return videos
    for json_file in sorted(folder.glob("*.json")):
        videos.append(json.loads(json_file.read_text()))
        if limit is not None and len(videos) >= limit:
            break
    return videos


def snippet_statistics(videos):
    """Return a dict of mean values over all snippets of the given videos (None if there are none)."""
    durations = []
    words_per_snippet = []
    with_punctuation = 0
    starts_upper = 0
    letters = 0
    upper_letters = 0
    overlapping = 0
    gaps = []
    snippet_count = 0
    for video in videos:
        snippets = video["snippets"]
        for index, snippet in enumerate(snippets):
            text = snippet["text"]
            snippet_count += 1
            durations.append(snippet["duration"])
            words_per_snippet.append(len(WORD.findall(text)))
            if SENTENCE_PUNCTUATION.search(text):
                with_punctuation += 1
            stripped = text.strip()
            if stripped and stripped[0].isupper():
                starts_upper += 1
            for character in text:
                if character.isalpha():
                    letters += 1
                    if character.isupper():
                        upper_letters += 1
            if index + 1 < len(snippets):
                next_start = snippets[index + 1]["start"]
                if snippet["start"] + snippet["duration"] > next_start + 0.01:
                    overlapping += 1
                gaps.append(next_start - snippet["start"])
    if snippet_count == 0:
        return None
    return {
        "videos": len(videos),
        "snippets": snippet_count,
        "snippets_per_video": snippet_count / len(videos),
        "duration_mean": statistics.mean(durations),
        "duration_median": statistics.median(durations),
        "start_step_median": statistics.median(gaps) if gaps else None,
        "words_mean": statistics.mean(words_per_snippet),
        "punctuation_share": with_punctuation / snippet_count,
        "starts_upper_share": starts_upper / snippet_count,
        "upper_letter_share": upper_letters / letters if letters else 0.0,
        "overlapping_share": overlapping / snippet_count,
    }


def format_statistics_table(rows):
    lines = [
        "| Set | Videos | Snippets/video | Duration mean (s) | Duration median (s) | Start step median (s) "
        "| Words/snippet | With punctuation | Starts upper case | Upper-case letters | Overlaps next |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, stats in rows:
        lines.append(
            "| {} | {} | {:.0f} | {:.2f} | {:.2f} | {:.2f} | {:.1f} | {:.0%} | {:.0%} | {:.1%} | {:.0%} |".format(
                name,
                stats["videos"],
                stats["snippets_per_video"],
                stats["duration_mean"],
                stats["duration_median"],
                stats["start_step_median"] or 0.0,
                stats["words_mean"],
                stats["punctuation_share"],
                stats["starts_upper_share"],
                stats["upper_letter_share"],
                stats["overlapping_share"],
            )
        )
    return "\n".join(lines)


def normalized_words(text):
    return " ".join(WORD.findall(text.lower()))


def start_differences(browser_snippets, training_snippets):
    """For each browser snippet: start difference to the most similar training snippet nearby.

    Only snippets with a text similarity >= 0.8 are used, so a different line
    split does not count as a time shift. Search window: +-30 s.
    """
    differences = []
    for browser_snippet in browser_snippets:
        browser_text = normalized_words(browser_snippet["text"])
        if len(browser_text) < 12:
            continue
        best_ratio = 0.0
        best_difference = None
        for training_snippet in training_snippets:
            if abs(training_snippet["start"] - browser_snippet["start"]) > 30:
                continue
            ratio = SequenceMatcher(None, browser_text, normalized_words(training_snippet["text"])).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_difference = browser_snippet["start"] - training_snippet["start"]
        if best_ratio >= 0.8:
            differences.append(best_difference)
    return differences


def find_training_video(video_id):
    for folder in [DATA_DIR / "videos", DATA_DIR / "eval" / "de_ext", DATA_DIR / "eval" / "de_calib", DATA_DIR / "eval" / "de"]:
        candidate = folder / (video_id + ".json")
        if candidate.exists():
            return json.loads(candidate.read_text())
    return None


def main():
    rows = []
    for name, folder in SETS:
        limit = EXTERNAL_LIMIT if "external" in name else None
        stats = snippet_statistics(load_videos(folder, limit))
        if stats is not None:
            rows.append((name, stats))

    # The live set split by what the browser delivered: language and ASR vs manual track.
    live_videos = load_videos(DATA_DIR / "eval" / "live")
    groups = {}
    for video in live_videos:
        kind = "asr" if video.get("track", {}).get("kind") == "asr" else "manual"
        key = "live {} {} ({})".format(video.get("language", "?"), kind, video.get("payload_format", "?"))
        groups.setdefault(key, []).append(video)
    for key in sorted(groups):
        rows.append((key, snippet_statistics(groups[key])))
    print(format_statistics_table(rows))

    reference_dir = DATA_DIR / "live_reference"
    print()
    print("Same video, browser vs training data (start difference of matching snippets, browser minus training):")
    for browser_video in load_videos(reference_dir):
        training_video = find_training_video(browser_video["video_id"])
        if training_video is None:
            continue
        differences = start_differences(browser_video["snippets"], training_video["snippets"])
        browser_stats = snippet_statistics([browser_video])
        training_stats = snippet_statistics([training_video])
        if len(differences) == 0:
            print("  {}: no matching snippets".format(browser_video["video_id"]))
            continue
        print(
            "  {} ({} {}, {}): {} matched, median {:+.3f} s, mean {:+.3f} s, min {:+.3f}, max {:+.3f}; "
            "snippets browser {} vs training {}, words/snippet {:.1f} vs {:.1f}".format(
                browser_video["video_id"],
                browser_video.get("source"),
                browser_video.get("payload_format"),
                browser_video.get("track", {}).get("vssId"),
                len(differences),
                statistics.median(differences),
                statistics.mean(differences),
                min(differences),
                max(differences),
                browser_stats["snippets"],
                training_stats["snippets"],
                browser_stats["words_mean"],
                training_stats["words_mean"],
            )
        )


if __name__ == "__main__":
    main()
