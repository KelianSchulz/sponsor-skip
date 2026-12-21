"""Evaluate keyword, ml and embed on videos that were never used for training (v3).

Usage (from the backend/ folder):
    python evaluate.py                          # table per method and language
    python evaluate.py --per-video              # plus one line per video
    python evaluate.py --eval-dir /path/to/data/eval   # e.g. the main repo's data from a worktree
    python evaluate.py --english-test-split     # plus the 16 held-out English videos of data/videos
    python evaluate.py --eval-folders de de_ext # other test folders (language = part before "_")
    python evaluate.py --english-test-split --external-dir data/external/videos_en   # retrain with external videos too
    python evaluate.py --ml-model path/to/ml-old.joblib --embed-model path/to/embed-old.joblib   # older versions

Reads {eval-dir}/{folder}/*.json (collected with collect_dataset.py --output-dir
data/eval/{language}). The detectors run on the saved snippets, so no YouTube
request is made. SponsorBlock's sponsor segments are the ground truth.

All metrics are on segment level, in seconds, because that is what the user
experiences: how much of the skipped time was really an ad, and how much of
the ad was skipped.

--english-test-split: there are no separate English evaluation videos yet, so
this option uses the 16 test videos that train_model.split_videos() holds back
from data/videos. The shipped ml/embed models were trained on ALL 78 videos,
including these 16, so ml and embed are retrained in memory on the other 62
first (see evaluate_english_test_split). Nothing is saved. With --external-dir
the retraining also uses those external videos (never a test video, checked),
so "62 own videos" (v3) and "62 own + external" (v4) are measured on the same 16.

--ml-model / --embed-model: use these model files instead of the ones of the
current DETECTOR_VERSION. This is how an old version (e.g. v3) is measured
with the same code and the same videos as the new one. For the English test
split, the embed English threshold is read from the --embed-model file.
"""

import argparse
import json
from pathlib import Path

import joblib

import embed_detector
import hashlib

import keyword_detector
import ml_detector
import store_detector
import train_model

DEFAULT_EVAL_DIR = Path(__file__).parent / "data" / "eval"
# Only these folders are test data. data/eval/de_calib is deliberately NOT in
# this list: it is the calibration split the German threshold is tuned on, so
# scoring on it would measure on data the model was fitted to and look too good.
DEFAULT_EVAL_FOLDERS = ["en", "de"]
DEFAULT_VIDEOS_DIR = train_model.VIDEOS_DIR
# Shown in the language column, so these rows are never mistaken for data/eval/en.
ENGLISH_TEST_SPLIT_LABEL = "en (test split)"
DETECTORS = {
    "keyword": keyword_detector,
    "ml": ml_detector,
    "embed": embed_detector,
    # What the browser extension runs: en -> ml, other languages -> keyword.
    "store": store_detector,
}
# data/eval/live: captions collected through the extension's own path in Chrome
# (tools/collect_live_set.js). Split into a calibration half (rules may be tuned on it)
# and a test half (only measured). The two videos below were studied in detail while
# diagnosing the "button before the sponsor" bug, so they always go to calibration.
LIVE_FOLDER = "live"
LIVE_INSPECTED_VIDEO_IDS = {"1RsKsEpUH3c", "XPct6sCkkpU"}
# A true segment counts as "hit" when a detected segment overlaps it at least this much (see iou()).
IOU_HIT_THRESHOLD = 0.5


def load_videos(videos_dir):
    videos = []
    for json_file in sorted(videos_dir.glob("*.json")):
        videos.append(json.loads(json_file.read_text()))
    return videos


def is_live_calibration_video(video_id):
    """Deterministic half split by a hash of the id, so it never changes between runs or machines."""
    if video_id in LIVE_INSPECTED_VIDEO_IDS:
        return True
    return int(hashlib.md5(video_id.encode("utf-8")).hexdigest(), 16) % 2 == 0


def load_live_videos(eval_dir, part):
    """part: "all", "calib" or "test".

    Prefers frozen eval/live_calib and eval/live_test folders when present;
    falls back to legacy eval/live + hash split (used in older unit tests).
    """
    calib_dir = eval_dir / "live_calib"
    test_dir = eval_dir / "live_test"
    if calib_dir.is_dir() or test_dir.is_dir():
        videos = []
        if part in ("all", "calib") and calib_dir.is_dir():
            videos.extend(load_videos(calib_dir))
        if part in ("all", "test") and test_dir.is_dir():
            videos.extend(load_videos(test_dir))
        return videos

    videos = []
    for video in load_videos(eval_dir / LIVE_FOLDER):
        is_calibration = is_live_calibration_video(video["video_id"])
        if part == "all" or (part == "calib" and is_calibration) or (part == "test" and not is_calibration):
            videos.append(video)
    return videos


def language_of_folder(folder_name):
    """ "de_ext" -> "de", "en" -> "en": the language is the part before the first "_".

    The detectors need the language code (embed picks its threshold by it),
    while a folder name can say more (de_ext = the larger German test set).
    """
    return folder_name.split("_")[0]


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


def matched_overshoots(detected_segments, true_segments):
    """Return a list of overshoot values (seconds) for overlapping detections.

    Each detected segment that overlaps at least one true segment is paired with
    the true segment it overlaps most. Overshoot is max(0, detected.end - true.end):
    how many seconds past the real ad end the user would jump.
    """
    overshoots = []
    for detected_segment in detected_segments:
        best_true = best_matching_true_segment(detected_segment, true_segments)
        if best_true is not None:
            overshoots.append(max(0.0, detected_segment["end"] - best_true["end"]))
    return overshoots


def best_matching_true_segment(detected_segment, true_segments):
    """The true segment that overlaps detected_segment most, or None if none overlaps."""
    best_true = None
    best_overlap = 0.0
    for true_segment in true_segments:
        overlap = interval_overlap(detected_segment, true_segment)
        if overlap > best_overlap:
            best_overlap = overlap
            best_true = true_segment
    return best_true


def signed_boundary_errors(detected_segments, true_segments):
    """Return (start_errors, end_errors) in seconds for detections that overlap a true segment.

    Signed on purpose: negative = too early, positive = too late. A detection
    that starts 40 s before the ad (button shows during normal content) and one
    that starts 40 s inside the ad (ad plays before the button) are different
    bugs, and an absolute error would hide which one we have.
    """
    start_errors = []
    end_errors = []
    for detected_segment in detected_segments:
        best_true = best_matching_true_segment(detected_segment, true_segments)
        if best_true is not None:
            start_errors.append(detected_segment["start"] - best_true["start"])
            end_errors.append(detected_segment["end"] - best_true["end"])
    return start_errors, end_errors


def count_detections_outside(detected_segments, true_segments):
    """Return (completely_before, completely_after) counts for detections without any overlap.

    Each such detection is compared with the NEAREST true segment: "before" means it
    ends before that ad starts (e.g. only the lead-up to the announcement was
    detected), "after" means it starts after the ad ended.
    Videos without a true segment add nothing here (there is no ad to be before/after).
    """
    completely_before = 0
    completely_after = 0
    if len(true_segments) == 0:
        return completely_before, completely_after
    for detected_segment in detected_segments:
        if best_matching_true_segment(detected_segment, true_segments) is not None:
            continue
        nearest_true = None
        nearest_distance = None
        for true_segment in true_segments:
            if detected_segment["end"] <= true_segment["start"]:
                distance = true_segment["start"] - detected_segment["end"]
            else:
                distance = detected_segment["start"] - true_segment["end"]
            if nearest_distance is None or distance < nearest_distance:
                nearest_distance = distance
                nearest_true = true_segment
        if detected_segment["end"] <= nearest_true["start"]:
            completely_before += 1
        else:
            completely_after += 1
    return completely_before, completely_after


def overshoot_metrics(detected_segments, true_segments):
    """Return (total_overshoot_seconds, matched_detection_count) for overlapping detections."""
    overshoots = matched_overshoots(detected_segments, true_segments)
    overshoot_sum = 0.0
    for overshoot in overshoots:
        overshoot_sum += overshoot
    return overshoot_sum, len(overshoots)


def percentile_value(values, percentile):
    """Return the linear-interpolated percentile (0–100) of values, or None if empty.

    Matches numpy.percentile's default linear interpolation without pulling numpy
    into evaluate.py.
    """
    if len(values) == 0:
        return None
    sorted_values = sorted(values)
    position = (percentile / 100.0) * (len(sorted_values) - 1)
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = position - lower_index
    return sorted_values[lower_index] + fraction * (sorted_values[upper_index] - sorted_values[lower_index])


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

    overshoots = matched_overshoots(detected, true)
    overshoot_sum = 0.0
    for overshoot in overshoots:
        overshoot_sum += overshoot
    start_errors, end_errors = signed_boundary_errors(detected, true)
    completely_before, completely_after = count_detections_outside(detected, true)

    return {
        "overlap_seconds": overlap,
        "detected_seconds": detected_seconds,
        "true_seconds": true_seconds,
        "precision": precision,
        "recall": recall,
        "f1": f1_score(precision, recall),
        "true_segment_count": len(true),
        "hit_segment_count": count_hit_segments(detected, true),
        "overshoot_seconds": overshoot_sum,
        "matched_segment_count": len(overshoots),
        "overshoots": overshoots,
        "start_errors": start_errors,
        "end_errors": end_errors,
        "detected_segment_count": len(detected),
        "detections_completely_before": completely_before,
        "detections_completely_after": completely_after,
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
    overshoot_sum = 0.0
    matched_segment_sum = 0
    all_overshoots = []
    videos_overshoot_over_10s = 0
    all_start_errors = []
    all_end_errors = []
    detected_segment_sum = 0
    completely_before_sum = 0
    completely_after_sum = 0
    for result in video_results:
        # .get(): results built by older code or by hand in tests may lack these keys.
        all_start_errors.extend(result.get("start_errors", []))
        all_end_errors.extend(result.get("end_errors", []))
        if result["true_seconds"] > 0:
            detected_segment_sum += result.get("detected_segment_count", 0)
        completely_before_sum += result.get("detections_completely_before", 0)
        completely_after_sum += result.get("detections_completely_after", 0)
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
        overshoot_sum += result["overshoot_seconds"]
        matched_segment_sum += result["matched_segment_count"]
        video_overshoots = result.get("overshoots", [])
        has_large_overshoot = False
        for overshoot in video_overshoots:
            all_overshoots.append(overshoot)
            if overshoot > 10.0:
                has_large_overshoot = True
        if has_large_overshoot:
            videos_overshoot_over_10s += 1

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
    mean_overshoot_seconds = None
    if matched_segment_sum > 0:
        mean_overshoot_seconds = overshoot_sum / matched_segment_sum
    p90_overshoot_seconds = percentile_value(all_overshoots, 90)
    max_overshoot_seconds = None
    if len(all_overshoots) > 0:
        max_overshoot_seconds = max(all_overshoots)

    share_before = None
    share_after = None
    if detected_segment_sum > 0:
        share_before = completely_before_sum / detected_segment_sum
        share_after = completely_after_sum / detected_segment_sum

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
        "mean_overshoot_seconds": mean_overshoot_seconds,
        "p90_overshoot_seconds": p90_overshoot_seconds,
        "max_overshoot_seconds": max_overshoot_seconds,
        "videos_overshoot_over_10s": videos_overshoot_over_10s,
        "matched_detections": len(all_start_errors),
        "mean_start_error_seconds": mean_of_defined(all_start_errors),
        "p10_start_error_seconds": percentile_value(all_start_errors, 10),
        "p90_start_error_seconds": percentile_value(all_start_errors, 90),
        "mean_end_error_seconds": mean_of_defined(all_end_errors),
        "p10_end_error_seconds": percentile_value(all_end_errors, 10),
        "p90_end_error_seconds": percentile_value(all_end_errors, 90),
        "detected_segments_in_ad_videos": detected_segment_sum,
        "share_completely_before": share_before,
        "share_completely_after": share_after,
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
        "| P (pooled) | R (pooled) | F1 (pooled) | Segments hit (IoU ≥ 0.5) "
        "| Overshoot (s) | Overshoot p90 (s) | Overshoot max (s) | Videos > 10s overshoot |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for language, method_name, summary in summary_rows:
        hit_text = "{} ({}/{})".format(
            format_number(summary["hit_share"]), summary["hit_segments"], summary["true_segments"]
        )
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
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
                format_number(summary["mean_overshoot_seconds"]),
                format_number(summary["p90_overshoot_seconds"]),
                format_number(summary["max_overshoot_seconds"]),
                summary["videos_overshoot_over_10s"],
            )
        )
    return "\n".join(lines)


def format_boundary_table(summary_rows):
    """Second Markdown table: signed boundary errors (negative = too early, positive = too late).

    p10 shows the "too early" tail, p90 the "too late" tail. The shares count
    detections that do not overlap any ad at all and lie completely before or after
    the nearest one, out of all detections in videos that have an ad.
    """
    lines = [
        "| Language | Method | Matched detections | Start error mean (s) | Start p10 (s) | Start p90 (s) "
        "| End error mean (s) | End p10 (s) | End p90 (s) | Completely before ad | Completely after ad |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for language, method_name, summary in summary_rows:
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                language,
                method_name,
                summary["matched_detections"],
                format_number(summary["mean_start_error_seconds"]),
                format_number(summary["p10_start_error_seconds"]),
                format_number(summary["p90_start_error_seconds"]),
                format_number(summary["mean_end_error_seconds"]),
                format_number(summary["p10_end_error_seconds"]),
                format_number(summary["p90_end_error_seconds"]),
                format_number(summary["share_completely_before"]),
                format_number(summary["share_completely_after"]),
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


def evaluate_all_methods(videos, language, language_label, per_video):
    """Run every detector on the videos; return one (language_label, method, summary) row per detector.

    language: passed to the detectors ("en", "de"). language_label: shown in the table.
    """
    summary_rows = []
    for method_name, detector in DETECTORS.items():
        video_results = []
        for video in videos:
            # Live videos mix languages: each file carries the language the browser saw.
            video_language = video.get("language") or language
            detected_segments = run_detector(detector, video["snippets"], video_language)
            result = evaluate_video(detected_segments, video["sponsor_segments"])
            video_results.append(result)
            if per_video:
                print_video_line(language_label, method_name, video["video_id"], result)
        summary_rows.append((language_label, method_name, summarize(video_results)))
    return summary_rows


def shipped_english_embed_threshold(embed_model_path=None):
    """The English threshold saved in the shipped embed model file (or in embed_model_path).

    It was chosen on validation videos taken from the 62 train videos only
    (train_model.py), never on the 16 test videos, so it is fair to reuse it.
    Read straight from the file, so embed_detector's loaded model is not touched.
    """
    if embed_model_path is None:
        embed_model_path = embed_detector.MODEL_PATH
    return joblib.load(embed_model_path)["threshold"]


def train_models_without_test_videos(train_videos, embed_model_path=None, embedding_cache=None):
    """Return (ml model, embed model) trained in memory on train_videos only.

    Same training code and settings as the shipped models, only without the
    test videos. The ml model is used with ml_detector's fixed threshold (0.5), like ml-v3.
    """
    texts, labels = train_model.build_texts_and_labels(train_videos)
    ml_model = train_model.train_pipeline(texts, labels)

    print("Embedding", len(texts), "training texts for embed (takes a few minutes without cache)...")
    embeddings = train_model.embed_videos(train_videos, embedding_cache)
    embed_classifier = train_model.train_embed_classifier(embeddings, labels)
    # Same dict layout as the saved embed model (see embed_detector.load_model).
    # No "thresholds_by_language": these rows are English only.
    embed_model = {"classifier": embed_classifier, "threshold": shipped_english_embed_threshold(embed_model_path)}
    return ml_model, embed_model


def evaluate_english_test_split(
    videos_dir, per_video, external_videos=None, eval_dir=None, embed_model_path=None, embedding_cache=None
):
    """Evaluate all methods on the held-out English test videos of train_model.py.

    Same split call and seed as train_model.py, so these are exactly the 16
    test videos of the snippet-level results in the README.
    external_videos: extra training videos (e.g. from data/external/videos_en).
    """
    if external_videos is None:
        external_videos = []
    if eval_dir is None:
        eval_dir = DEFAULT_EVAL_DIR
    videos = train_model.load_videos(videos_dir)
    if len(videos) < 3:
        print("Need at least 3 videos in", videos_dir, "- skipping the English test split")
        return []
    train_videos, test_videos = train_model.split_videos(videos, train_model.TEST_FRACTION, train_model.SPLIT_SEED)
    external_videos = train_model.remove_duplicate_videos(external_videos, videos)

    # Checked by code, not by hand: a single test video in the training data
    # would make the numbers too good without anybody noticing.
    training_ids = train_model.video_ids_of(train_videos) | train_model.video_ids_of(external_videos)
    problems = train_model.check_split_overlaps(training_ids, train_model.video_ids_of(test_videos), eval_dir)
    if len(problems) > 0:
        raise ValueError("Videos in more than one of training / calibration / test: " + "; ".join(problems))

    print(
        "English test split:", len(train_videos), "own +", len(external_videos),
        "external train videos (retrained in memory),", len(test_videos), "test videos",
    )
    ml_model, embed_model = train_models_without_test_videos(
        train_videos + external_videos, embed_model_path, embedding_cache
    )

    # The detectors keep their model in _loaded_model and only read the file
    # while it is None. Setting it makes them use the retrained models for this
    # run. try/finally puts the previous values back afterwards, even after an
    # error, so nothing outside this function ever sees the retrained models.
    previous_ml_model = ml_detector._loaded_model
    previous_embed_model = embed_detector._loaded_model
    ml_detector._loaded_model = ml_model
    embed_detector._loaded_model = embed_model
    try:
        return evaluate_all_methods(test_videos, "en", ENGLISH_TEST_SPLIT_LABEL, per_video)
    finally:
        ml_detector._loaded_model = previous_ml_model
        embed_detector._loaded_model = previous_embed_model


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
    parser.add_argument(
        "--english-test-split",
        action="store_true",
        help="also evaluate on the held-out English test videos of train_model.py (retrains ml and embed in memory)",
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=DEFAULT_VIDEOS_DIR,
        help="training videos for --english-test-split (default: data/videos next to this script)",
    )
    # nargs="+": one or more values after the option, collected in a list.
    parser.add_argument(
        "--eval-folders",
        nargs="+",
        default=DEFAULT_EVAL_FOLDERS,
        help="test folders inside --eval-dir (default: en de); the language is the part before '_'",
    )
    parser.add_argument(
        "--external-dir",
        type=Path,
        action="append",
        default=[],
        help="with --english-test-split: extra training videos for the retraining; can be repeated",
    )
    parser.add_argument("--ml-model", type=Path, default=None, help="ml model file to use instead of the current version")
    parser.add_argument("--embed-model", type=Path, default=None, help="embed model file to use instead of the current version")
    parser.add_argument("--embedding-cache", type=Path, default=None, help="folder to keep embeddings between runs")
    arguments = parser.parse_args(argument_list)

    # Print the exact model versions, so a table can always be traced back to them.
    print("Methods:")
    for method_name, detector in DETECTORS.items():
        print("  {:<8} {}".format(method_name, detector.METHOD_NAME))
    if arguments.ml_model is not None:
        print("  ml model file:   ", arguments.ml_model)
    if arguments.embed_model is not None:
        print("  embed model file:", arguments.embed_model)
    print()

    # Load the chosen files into the detectors for this run, and put the
    # previous models back at the end (try/finally, like evaluate_english_test_split).
    previous_ml_model = ml_detector._loaded_model
    previous_embed_model = embed_detector._loaded_model
    if arguments.ml_model is not None:
        ml_detector._loaded_model = joblib.load(arguments.ml_model)
    if arguments.embed_model is not None:
        embed_detector._loaded_model = joblib.load(arguments.embed_model)
    try:
        summary_rows = collect_summary_rows(arguments)
    finally:
        ml_detector._loaded_model = previous_ml_model
        embed_detector._loaded_model = previous_embed_model

    print()
    if len(summary_rows) == 0:
        print("No evaluation videos found in", arguments.eval_dir, "- nothing to report.")
        return
    print(format_summary_table(summary_rows))
    print()
    print("Boundary errors (negative = too early, positive = too late):")
    print(format_boundary_table(summary_rows))


def collect_summary_rows(arguments):
    summary_rows = []
    if arguments.english_test_split:
        external_videos = train_model.load_external_videos(arguments.external_dir)
        summary_rows.extend(
            evaluate_english_test_split(
                arguments.videos_dir,
                arguments.per_video,
                external_videos,
                arguments.eval_dir,
                arguments.embed_model,
                arguments.embedding_cache,
            )
        )

    for folder_name in arguments.eval_folders:
        # Never score on calibration videos: the German threshold was tuned on them.
        if train_model.is_calibration_folder(folder_name):
            print("Skipping", folder_name, "- calibration folders are not test data")
            continue
        if folder_name in ("live", "live_test"):
            # "live" = all live videos (includes the calibration half!), "live_test" = test half only.
            videos = load_live_videos(arguments.eval_dir, "all" if folder_name == "live" else "test")
            if len(videos) == 0:
                print("No live videos in", arguments.eval_dir, "- skipping", folder_name)
                continue
            by_lang = {}
            for video in videos:
                lang = video.get("language") or "unknown"
                by_lang.setdefault(lang, []).append(video)
            if len(by_lang) > 1:
                for lang in sorted(by_lang.keys()):
                    summary_rows.extend(
                        evaluate_all_methods(by_lang[lang], lang, folder_name + " (" + lang + ")", arguments.per_video)
                    )
            summary_rows.extend(evaluate_all_methods(videos, "", folder_name, arguments.per_video))
            continue
        videos_dir = arguments.eval_dir / folder_name
        if not videos_dir.is_dir():
            print("Folder", videos_dir, "does not exist - skipping", folder_name)
            continue
        videos = load_videos(videos_dir)
        if len(videos) == 0:
            print("No videos in", videos_dir, "- skipping", folder_name)
            continue

        summary_rows.extend(
            evaluate_all_methods(videos, language_of_folder(folder_name), folder_name, arguments.per_video)
        )
    return summary_rows


if __name__ == "__main__":
    main()
