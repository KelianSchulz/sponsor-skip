import chapter_detector


def test_is_sponsor_chapter_title_accepts_unambiguous_and_rejects_ambiguous():
    for title in [
        "Sponsor",
        "Werbung",
        "Anzeige",
        "Ad",
        "Ad Read",
        "Ad Break",
        "Sponsored by NordVPN",
        "War Thunder (sponsor)",
        "PIA VPN | AD",
        "Sponsor: Squarespace",
        "Werbung: Surfshark",
        "Opera GX Sponsorship",
        "Unser Sponsor",
        "Werbepartner",
    ]:
        assert chapter_detector.is_sponsor_chapter_title(title) is True, title

    for title in [
        "",
        "Intro",
        "Ads",  # bare plural is often a topic chapter
        "Ads & Intro",
        "Intro + Sponsor",
        'MrBeast rejecting Cyber Truck "ad"',
        "Decoding the trend of celebrities marrying after featuring in Manyavar ads",
        "Adding More Supply",
        "Download links",
    ]:
        assert chapter_detector.is_sponsor_chapter_title(title) is False, title


def test_sponsor_segments_from_chapters_bounds_and_silence_cap():
    chapters = [
        {"title": "Intro", "start": 0.0, "end": 30.0},
        {"title": "Sponsor", "start": 30.0, "end": 100.0},
        {"title": "Sponsor", "start": 200.0, "end": 600.0},  # > 180 s rejected
        {"title": "Werbung", "start": 700.0, "end": 705.0},  # < 10 s rejected
    ]
    # Snippets inside chapter [30, 100] stop at 84 s (> 6 s silence before 100 s).
    snippets = [
        {"text": "sponsor text", "start": 35.0, "duration": 4.0},
        {"text": "link in description", "start": 80.0, "duration": 4.0},
    ]
    segs = chapter_detector.sponsor_segments_from_chapters(chapters, snippets, end_offset_seconds=1.0)
    assert segs == [{"start": 30.0, "end": 83.0}]


def test_merge_chapter_and_detected_segments_replaces_overlapping_only():
    chapter_segs = [{"start": 100.0, "end": 160.0}]
    detected = [
        {"start": 95.0, "end": 120.0},  # overlaps chapter -> replaced
        {"start": 400.0, "end": 450.0},  # separate ad -> kept
    ]
    merged = chapter_detector.merge_chapter_and_detected_segments(chapter_segs, detected)
    assert merged == [{"start": 100.0, "end": 160.0}, {"start": 400.0, "end": 450.0}]
