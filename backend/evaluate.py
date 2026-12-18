"""Evaluate keyword, ml and embed on videos that were never used for training (v3).

Usage (from the backend/ folder):
    python evaluate.py                          # table per method and language
    python evaluate.py --per-video              # plus one line per video
    python evaluate.py --eval-dir /path/to/data/eval   # e.g. the main repo's data from a worktree

Reads {eval-dir}/{language}/*.json (collected with collect_dataset.py --output-dir
data/eval/{language}). The detectors run on the saved snippets, so no YouTube
request is made. SponsorBlock's sponsor segments are the ground truth.

All metrics are on segment level, in seconds, because that is what the user
experiences: how much of the skipped time was really an ad, and how much of
the ad was skipped.
"""

import argparse
import json
from pathlib import Path

import embed_detector
import keyword_detector
import ml_detector

DEFAULT_EVAL_DIR = Path(__file__).parent / "data" / "eval"
# Only these folders are test data. data/eval/de_calib is deliberately NOT in
# this list: it is the calibration split the German threshold is tuned on, so
# scoring on it would measure on data the model was fitted to and look too good.
LANGUAGES = ["en", "de"]
DETECTORS = {
    "keyword": keyword_detector,
    "ml": ml_detector,
    "embed": embed_detector,
}
# A true segment counts as "hit" when a detected segment overlaps it at least this much (see iou()).
IOU_HIT_THRESHOLD = 0.5


def load_videos(videos_dir):
    videos = []
    for json_file in sorted(videos_dir.glob("*.json")):
        videos.append(json.loads(json_file.read_text()))
    return videos


def run_detector(detector, snippets, language):
    """Call detector.detect_segments, with the language only if the detector wants it.

    Agreed interface: a detector that needs the language (e.g. for a
    per-language threshold) sets USES_LANGUAGE = True and then takes
    detect_segments(snippets, language). All others take only the snippets.
    """
    # getattr(module, "NAME", default) reads module.NAME, but returns the
    # default instead of raising an error when the module has no such name.
    # So older detectors without the constant simply count as "no language".
    if getattr(detector, "USES_LANGUAGE", False):
        return detector.detect_segments(snippets, language)
    return detector.detect_segments(snippets)


def merge_overlapping_segments(segments):
    """Return the segments sorted by start, with overlapping or touching ones merged into one.

    SponsorBlock can have two overlapping sponsor segments for one ad. Without
    merging, the overlap with a detection would be counted twice.
    """
    # key=lambda ...: a tiny inline function that tells sorted() to compare the segments by their start.
    sorted_segments = sorted(segments, key=lambda segment: segment["start"])
    merged_segments = []
    for segment in sorted_segments:
        if len(merged_segments) > 0 and segment["start"] <= merged_segments[-1]["end"]:
            # Overlaps the previous one: extend it instead of adding a new segment.
            merged_segments[-1]["end"] = max(merged_segments[-1]["end"], segment["end"])
        else:
            # A copy, so the caller's segments are not changed by the line above.
            merged_segments.append({"start": segment["start"], "end": segment["end"]})
    return merged_segments


def segment_length(segment):
    return segment["end"] - segment["start"]


def total_seconds(segments):
    total = 0.0
    for segment in segments:
        total += segment_length(segment)
    return total


def interval_overlap(first, second):
    """Seconds that two segments have in common (0 if they don't touch).

    The common part starts at the later of the two starts and ends at the
    earlier of the two ends. If that "end" comes before the "start", the
    segments are apart, and max(0, ...) turns the negative length into 0.

    Example: 10–50 s and 40–70 s -> starts max(10, 40) = 40, ends min(50, 70) = 50 -> 10 s.
    """
    latest_start = max(first["start"], second["start"])
    earliest_end = min(first["end"], second["end"])
    return max(0.0, earliest_end - latest_start)


def overlap_seconds(detected_segments, true_segments):
    """Seconds that are BOTH detected and truly sponsor.

    Sum over every (detected, true) pair. Correct only because both lists are
    merged first: inside each list no two segments overlap, so no second is
    counted twice.
    """
    total = 0.0
    for detected_segment in detected_segments:
        for true_segment in true_segments:
            total += interval_overlap(detected_segment, true_segment)
    return total


def iou(first, second):
    """Intersection over Union: common seconds / seconds covered by either segment.

    1.0 = identical, 0.0 = no overlap. Union = both lengths minus the common
    part (otherwise it would be counted twice).
    Example: 10–50 s and 40–70 s -> 10 / (40 + 30 - 10) = 0.17.
    """
    intersection = interval_overlap(first, second)
    union = segment_length(first) + segment_length(second) - intersection
    if union == 0:
        return 0.0
    return intersection / union


def count_hit_segments(detected_segments, true_segments):
    """Number of true segments whose best-matching detected segment has IoU >= IOU_HIT_THRESHOLD.

    Overlap in seconds alone would also reward one huge detection that covers
    the whole video. IoU only counts a true segment as found when a detected
    segment matches it in position AND length.
    """
    hits = 0
    for true_segment in true_segments:
        best_iou = 0.0
        for detected_segment in detected_segments:
            best_iou = max(best_iou, iou(detected_segment, true_segment))
        if best_iou >= IOU_HIT_THRESHOLD:
            hits += 1
    return hits


def f1_score(precision, recall):
    """Harmonic mean of precision and recall: F1 = 2 * P * R / (P + R).

    Unlike the normal average it is only high when BOTH are high: skipping the
    whole video (R = 1, P tiny) or one perfect second (P = 1, R tiny) both give
    a low F1.

    Undefined values (None):
    - recall undefined (no true segment): F1 is undefined too, there was nothing to find.
    - precision undefined but recall defined (nothing detected, but there was an
      ad): recall is 0 then, and missing the ad completely is the worst result,
      so F1 = 0.
    """
    if recall is None:
        return None
    if precision is None:
        return 0.0
    if precision + recall == 0:
        # Both 0: the formula would divide by zero, but "nothing right" is simply 0.
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_video(detected_segments, true_segments):
    """Return the metrics of one video for one method.

    Edge cases (None = undefined, left out of the per-video means):
    - detections and ad:          P, R, F1 all defined.
    - no detection, but an ad:    P undefined (0 / 0), R = 0, F1 = 0.
    - ad-free video, detections:  P = 0 (everything skipped was wrong), R and F1 undefined.
    - ad-free video, no detection: P, R, F1 all undefined (counted, but not in the means).
    """
    detected = merge_overlapping_segments(detected_segments)
    true = merge_overlapping_segments(true_segments)

    overlap = overlap_seconds(detected, true)
    detected_seconds = total_seconds(detected)
    true_seconds = total_seconds(true)

    # Precision: of the seconds we would skip, which share is really an ad?
    #   precision = overlap / detected seconds
    # Undefined when nothing was detected (0 / 0) instead of being scored as 0 or 1.
    precision = None
    if detected_seconds > 0:
        precision = overlap / detected_seconds

    # Recall: of the ad seconds, which share would we skip?
    #   recall = overlap / true seconds
    # Undefined for a video without any sponsor segment: there is nothing to find.
    recall = None
    if true_seconds > 0:
        recall = overlap / true_seconds

    return {
        "overlap_seconds": overlap,
        "detected_seconds": detected_seconds,
        "true_seconds": true_seconds,
        "precision": precision,
        "recall": recall,
        "f1": f1_score(precision, recall),
        "true_segment_count": len(true),
        "hit_segment_count": count_hit_segments(detected, true),
    }


def mean_of_defined(values):
    """Mean of the values that are not None, or None if there are none."""
    total = 0.0
    count = 0
    for value in values:
        if value is None:
            continue
        total += value
        count += 1
    if count == 0:
        return None
    return total / count


def summarize(video_results):
    """Combine the per-video results of one method and language into one table row."""
    precisions = []
    recalls = []
    f1_scores = []
    videos_without_detection = 0
    videos_without_true_segment = 0
    overlap_sum = 0.0
    detected_sum = 0.0
    true_sum = 0.0
    true_segment_sum = 0
    hit_segment_sum = 0
    for result in video_results:
        precisions.append(result["precision"])
        recalls.append(result["recall"])
        f1_scores.append(result["f1"])
        if result["detected_seconds"] == 0:
            videos_without_detection += 1
        if result["true_seconds"] == 0:
            videos_without_true_segment += 1
        overlap_sum += result["overlap_seconds"]
        detected_sum += result["detected_seconds"]
        true_sum += result["true_seconds"]
        true_segment_sum += result["true_segment_count"]
        hit_segment_sum += result["hit_segment_count"]

    # Pooled = all seconds of all videos together. Unlike the per-video mean,
    # a long video weighs more, and videos without detection still count.
    pooled_precision = None
    if detected_sum > 0:
        pooled_precision = overlap_sum / detected_sum
    pooled_recall = None
    if true_sum > 0:
        pooled_recall = overlap_sum / true_sum
    hit_share = None
    if true_segment_sum > 0:
        hit_share = hit_segment_sum / true_segment_sum

    return {
        "videos": len(video_results),
        "videos_without_detection": videos_without_detection,
        "videos_without_true_segment": videos_without_true_segment,
        "mean_precision": mean_of_defined(precisions),
        "mean_recall": mean_of_defined(recalls),
        "mean_f1": mean_of_defined(f1_scores),
        "pooled_precision": pooled_precision,
        "pooled_recall": pooled_recall,
        # Pooled F1 comes from the pooled P and R, not from averaging per-video F1s.
        "pooled_f1": f1_score(pooled_precision, pooled_recall),
        "hit_share": hit_share,
        "hit_segments": hit_segment_sum,
        "true_segments": true_segment_sum,
    }


def format_number(value):
    if value is None:
        return "–"
    return "{:.2f}".format(value)


def format_summary_table(summary_rows):
    """Return a Markdown table (can be pasted into the README). summary_rows: list of (language, method, summary)."""
    lines = [
        "| Language | Method | Videos | No true segment | No detection "
        "| P (mean/video) | R (mean/video) | F1 (mean/video) "
        "| P (pooled) | R (pooled) | F1 (pooled) | Segments hit (IoU ≥ 0.5) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for language, method_name, summary in summary_rows:
        hit_text = "{} ({}/{})".format(
            format_number(summary["hit_share"]), summary["hit_segments"], summary["true_segments"]
        )
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                language,
                method_name,
                summary["videos"],
                summary["videos_without_true_segment"],
                summary["videos_without_detection"],
                format_number(summary["mean_precision"]),
                format_number(summary["mean_recall"]),
                format_number(summary["mean_f1"]),
                format_number(summary["pooled_precision"]),
                format_number(summary["pooled_recall"]),
                format_number(summary["pooled_f1"]),
                hit_text,
            )
        )
    return "\n".join(lines)


def print_video_line(language, method_name, video_id, result):
    print(
        "  {} {:<8} {:<12} detected {:6.0f}s  true {:6.0f}s  overlap {:6.0f}s  P {}  R {}  F1 {}  hits {}/{}".format(
            language,
            method_name,
            video_id,
            result["detected_seconds"],
            result["true_seconds"],
            result["overlap_seconds"],
            format_number(result["precision"]),
            format_number(result["recall"]),
            format_number(result["f1"]),
            result["hit_segment_count"],
            result["true_segment_count"],
        )
    )


def main(argument_list=None):
    """argument_list: None = read the command line; tests pass their own list instead."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-video", action="store_true", help="also print one line per video")
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=DEFAULT_EVAL_DIR,
        help="folder with one subfolder per language (default: data/eval next to this script)",
    )
    arguments = parser.parse_args(argument_list)

    # Print the exact model versions, so a table can always be traced back to them.
    print("Methods:")
    for method_name, detector in DETECTORS.items():
        print("  {:<8} {}".format(method_name, detector.METHOD_NAME))
    print()

    summary_rows = []
    for language in LANGUAGES:
        videos_dir = arguments.eval_dir / language
        if not videos_dir.is_dir():
            print("Folder", videos_dir, "does not exist - skipping", language)
            continue
        videos = load_videos(videos_dir)
        if len(videos) == 0:
            print("No videos in", videos_dir, "- skipping", language)
            continue

        for method_name, detector in DETECTORS.items():
            video_results = []
            for video in videos:
                detected_segments = run_detector(detector, video["snippets"], language)
                result = evaluate_video(detected_segments, video["sponsor_segments"])
                video_results.append(result)
                if arguments.per_video:
                    print_video_line(language, method_name, video["video_id"], result)
            summary_rows.append((language, method_name, summarize(video_results)))

    print()
    if len(summary_rows) == 0:
        print("No evaluation videos found in", arguments.eval_dir, "- nothing to report.")
        return
    print(format_summary_table(summary_rows))


if __name__ == "__main__":
    main()
