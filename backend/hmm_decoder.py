"""Two-state Hidden Markov Model (content / sponsor) with log-space Viterbi decoding.

Why: instead of ad-hoc gap-merging thresholds, a 2-state HMM learns how often a
video enters and stays inside a sponsor read directly from labelled training
sequences, and finds the globally optimal state sequence over per-snippet
classifier probabilities.

Same algorithm as viterbiDecodeSegments() in extension/detector.js (parity-tested).
"""

import math

import segment_merging

PROBABILITY_EPSILON = 1e-6
DEFAULT_MAX_GAP_SECONDS = 15.0
MIN_LEARNED_SEGMENT_SECONDS = 10.0


def _percentile(values, percentile):
    if len(values) == 0:
        return None
    sorted_values = sorted(values)
    position = (percentile / 100.0) * (len(sorted_values) - 1)
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = position - lower_index
    return sorted_values[lower_index] + fraction * (sorted_values[upper_index] - sorted_values[lower_index])


def _snippet_is_sponsor(snippet, sponsor_segments):
    if "is_sponsor" in snippet:
        return bool(snippet["is_sponsor"])
    middle = float(snippet["start"]) + float(snippet["duration"]) / 2.0
    for seg in sponsor_segments:
        if seg["start"] <= middle < seg["end"]:
            return True
    return False


def learn_hmm_parameters(videos, min_duration_percentile=2.0):
    """Learn initial log-probabilities, 2x2 log-transition matrix, and min segment duration."""
    init_counts = [1, 1]  # Laplace smoothing (+1)
    trans_counts = [[1, 1], [1, 1]]
    durations = []

    for video in videos:
        sponsor_segments = video.get("sponsor_segments") or []
        for seg in sponsor_segments:
            length = float(seg["end"]) - float(seg["start"])
            if length >= MIN_LEARNED_SEGMENT_SECONDS:
                durations.append(length)

        snippets = video.get("snippets") or []
        if len(snippets) == 0:
            continue
        states = []
        for snippet in snippets:
            states.append(1 if _snippet_is_sponsor(snippet, sponsor_segments) else 0)

        init_counts[states[0]] += 1
        for index in range(1, len(states)):
            prev_end = segment_merging.capped_snippet_end(snippets[index - 1])
            gap = float(snippets[index]["start"]) - prev_end
            if gap > DEFAULT_MAX_GAP_SECONDS:
                init_counts[states[index]] += 1
            else:
                trans_counts[states[index - 1]][states[index]] += 1

    init_total = float(init_counts[0] + init_counts[1])
    log_init = [
        round(math.log(init_counts[0] / init_total), 6),
        round(math.log(init_counts[1] / init_total), 6),
    ]
    log_trans = []
    for state in (0, 1):
        row_total = float(trans_counts[state][0] + trans_counts[state][1])
        log_trans.append(
            [
                round(math.log(trans_counts[state][0] / row_total), 6),
                round(math.log(trans_counts[state][1] / row_total), 6),
            ]
        )

    min_segment_seconds = MIN_LEARNED_SEGMENT_SECONDS
    if len(durations) > 0:
        pct_val = _percentile(durations, min_duration_percentile)
        if pct_val is not None:
            min_segment_seconds = max(MIN_LEARNED_SEGMENT_SECONDS, round(float(pct_val), 1))

    return {
        "log_init": log_init,
        "log_trans": log_trans,
        "min_segment_seconds": min_segment_seconds,
        "max_gap_seconds": DEFAULT_MAX_GAP_SECONDS,
        "emission_scale": 1.0,
        "prior_offset": 0.0,
    }


def viterbi_decode_states(snippets, sponsor_probabilities, hmm_params):
    """Return the most likely state sequence (list of 0/1) via log-space Viterbi."""
    count = len(snippets)
    if count == 0:
        return []

    log_init = hmm_params["log_init"]
    log_trans = hmm_params["log_trans"]
    emission_scale = float(hmm_params.get("emission_scale", 1.0))
    prior_offset = float(hmm_params.get("prior_offset", 0.0))
    max_gap_seconds = float(hmm_params.get("max_gap_seconds", DEFAULT_MAX_GAP_SECONDS))

    def emit(prob):
        p = float(prob)
        if p < PROBABILITY_EPSILON:
            p = PROBABILITY_EPSILON
        elif p > 1.0 - PROBABILITY_EPSILON:
            p = 1.0 - PROBABILITY_EPSILON
        e0 = emission_scale * math.log(1.0 - p)
        e1 = emission_scale * math.log(p) - prior_offset
        return e0, e1

    # Viterbi dynamic programming table (2 states per time step).
    backpointers = [[0, 0] for _ in range(count)]
    e0, e1 = emit(sponsor_probabilities[0])
    prev_0 = log_init[0] + e0
    prev_1 = log_init[1] + e1

    for t in range(1, count):
        prev_end = segment_merging.capped_snippet_end(snippets[t - 1])
        gap = float(snippets[t]["start"]) - prev_end
        e0, e1 = emit(sponsor_probabilities[t])

        if gap > max_gap_seconds:
            # Break transition across long silence/music gaps: re-enter via initial prior.
            best_prev = 0 if prev_0 >= prev_1 else 1
            best_val = prev_0 if best_prev == 0 else prev_1
            backpointers[t][0] = best_prev
            backpointers[t][1] = best_prev
            curr_0 = best_val + log_init[0] + e0
            curr_1 = best_val + log_init[1] + e1
        else:
            cand_00 = prev_0 + log_trans[0][0]
            cand_10 = prev_1 + log_trans[1][0]
            if cand_00 >= cand_10:
                curr_0 = cand_00 + e0
                backpointers[t][0] = 0
            else:
                curr_0 = cand_10 + e0
                backpointers[t][0] = 1

            cand_01 = prev_0 + log_trans[0][1]
            cand_11 = prev_1 + log_trans[1][1]
            if cand_01 >= cand_11:
                curr_1 = cand_01 + e1
                backpointers[t][1] = 0
            else:
                curr_1 = cand_11 + e1
                backpointers[t][1] = 1

        prev_0 = curr_0
        prev_1 = curr_1

    states = [0] * count
    states[count - 1] = 0 if prev_0 >= prev_1 else 1
    for t in range(count - 1, 0, -1):
        states[t - 1] = backpointers[t][states[t]]
    return states


def viterbi_decode_segments(
    snippets,
    sponsor_probabilities,
    hmm_params,
    end_offset_seconds=1.0,
    max_snippet_duration=segment_merging.MAX_SNIPPET_DURATION_SECONDS,
    right_edge_score_fn=None,
    right_trim_threshold=0.0,
    right_trim_max_steps=2,
):
    """Decode snippet sponsor probabilities into [{"start", "end"}] segments with Viterbi."""
    if len(snippets) == 0:
        return []

    states = viterbi_decode_states(snippets, sponsor_probabilities, hmm_params)
    min_segment_seconds = float(hmm_params.get("min_segment_seconds", MIN_LEARNED_SEGMENT_SECONDS))
    max_gap_seconds = float(hmm_params.get("max_gap_seconds", DEFAULT_MAX_GAP_SECONDS))

    runs = []
    current_run = []
    for index in range(len(states)):
        if states[index] == 1:
            if len(current_run) > 0:
                prev_end = segment_merging.capped_snippet_end(snippets[current_run[-1]], max_snippet_duration)
                gap = float(snippets[index]["start"]) - prev_end
                if gap > max_gap_seconds:
                    runs.append(current_run)
                    current_run = [index]
                else:
                    current_run.append(index)
            else:
                current_run = [index]
        else:
            if len(current_run) > 0:
                runs.append(current_run)
                current_run = []
    if len(current_run) > 0:
        runs.append(current_run)

    segments = []
    for run in runs:
        end_pos = len(run) - 1
        if right_edge_score_fn is not None and right_trim_threshold > 0.0:
            steps = 0
            while end_pos > 0 and steps < right_trim_max_steps:
                if right_edge_score_fn(run[end_pos]) < right_trim_threshold:
                    end_pos -= 1
                    steps += 1
                else:
                    break

        start = float(snippets[run[0]]["start"])
        raw_end = segment_merging.capped_snippet_end(snippets[run[end_pos]], max_snippet_duration)
        end = max(start, raw_end - end_offset_seconds) if end_offset_seconds > 0.0 else raw_end
        if end - start < min_segment_seconds:
            continue
        segments.append({"start": start, "end": end})
    return segments
