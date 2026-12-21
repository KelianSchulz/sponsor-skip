import hmm_decoder


def make_video(sponsor_range, count=40, step=4.0):
    snippets = []
    for i in range(count):
        start = i * step
        is_sp = sponsor_range[0] <= start + step / 2 < sponsor_range[1]
        snippets.append({"text": "x", "start": start, "duration": step, "is_sponsor": is_sp})
    return {
        "video_id": "v1",
        "sponsor_segments": [{"start": sponsor_range[0], "end": sponsor_range[1]}],
        "snippets": snippets,
    }


def test_learn_hmm_parameters_and_viterbi_bridges_single_dip():
    videos = [make_video((40.0, 60.0)), make_video((60.0, 120.0))]
    params = hmm_decoder.learn_hmm_parameters(videos)
    assert params["log_trans"][0][0] > params["log_trans"][0][1]
    assert params["log_trans"][1][1] > params["log_trans"][1][0]
    assert params["min_segment_seconds"] >= 10.0

    snippets = [{"text": "w", "start": i * 4.0, "duration": 4.0} for i in range(25)]
    # Clear sponsor block at indices 8..16 with one dip at index 12 (p=0.35), plus one isolated spike at index 2.
    probs = [0.05] * 25
    probs[2] = 0.80  # single spike -> suppressed by entry transition cost
    for i in range(8, 17):
        probs[i] = 0.90
    probs[12] = 0.35  # brief dip inside ad -> bridged by stay probability

    segments = hmm_decoder.viterbi_decode_segments(snippets, probs, params, end_offset_seconds=1.0)
    assert len(segments) == 1
    assert segments[0]["start"] == 32.0
    assert segments[0]["end"] == 67.0
