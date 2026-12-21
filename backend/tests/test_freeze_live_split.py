import json

import freeze_live_split


def write_live_video(folder, video_id, language, channel, collected_at):
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "video_id": video_id,
        "language": language,
        "channel": channel,
        "channel_id": "ch_" + channel,
        "sponsor_segments": [{"start": 10.0, "end": 40.0}],
        "snippets": [],
        "collected_at": collected_at,
    }
    (folder / (video_id + ".json")).write_text(json.dumps(record), encoding="utf-8")


def test_freeze_live_split_preserves_pinned_and_hits_min_test(tmp_path):
    live_dir = tmp_path / "live"
    # Two inspected v7 videos + 28 more EN + 30 DE = 60 videos across 30 channels.
    write_live_video(live_dir, "1RsKsEpUH3c", "de", "Desy", "2026-12-20T18:00:00Z")
    write_live_video(live_dir, "XPct6sCkkpU", "de", "GameStar", "2026-12-20T18:00:00Z")
    for idx in range(30):
        write_live_video(live_dir, f"en_vid_{idx:04d}", "en", f"en_ch_{idx % 15}", "2026-12-21T07:00:00Z")
    for idx in range(28):
        write_live_video(live_dir, f"de_vid_{idx:04d}", "de", f"de_ch_{idx % 14}", "2026-12-21T07:00:00Z")

    calib_ids, test_ids = freeze_live_split.freeze(tmp_path, min_test=42)

    assert len(test_ids) >= 42
    assert len(calib_ids) + len(test_ids) == 60
    assert set(calib_ids).isdisjoint(set(test_ids))
    assert "1RsKsEpUH3c" in calib_ids
    assert "XPct6sCkkpU" in calib_ids
    assert (tmp_path / "live_calib" / "video_ids.txt").exists()
    assert (tmp_path / "live_test" / "video_ids.txt").exists()
    assert not live_dir.exists()
