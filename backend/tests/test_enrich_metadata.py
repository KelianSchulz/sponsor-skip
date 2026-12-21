import enrich_metadata


def test_parse_iso8601_duration():
    assert enrich_metadata.parse_iso8601_duration("PT15M44S") == 944.0
    assert enrich_metadata.parse_iso8601_duration("PT1H2M3S") == 3723.0
    assert enrich_metadata.parse_iso8601_duration("PT45S") == 45.0
    assert enrich_metadata.parse_iso8601_duration("invalid") is None


def test_parse_chapters_from_description():
    description = "Intro text\n0:00 Intro\n1:30 Werbung\n2:45 Hauptteil\n"
    chapters = enrich_metadata.parse_chapters_from_description(description, 600.0)
    assert chapters == [
        {"title": "Intro", "start": 0.0, "end": 90.0},
        {"title": "Werbung", "start": 90.0, "end": 165.0},
        {"title": "Hauptteil", "start": 165.0, "end": 600.0},
    ]
    assert enrich_metadata.parse_chapters_from_description("0:00 Only\n1:00 Two", 200.0) == []
    assert enrich_metadata.parse_chapters_from_description("0:15 Late\n1:00 Mid\n2:00 End", 200.0) == []


def test_segments_by_category_filters_action_votes_and_short_sponsors():
    raw = [
        {"category": "sponsor", "actionType": "skip", "votes": 2, "segment": [10.0, 50.0]},
        {"category": "sponsor", "actionType": "skip", "votes": 1, "segment": [60.0, 65.0]},  # too short (<10s)
        {"category": "sponsor", "actionType": "skip", "votes": -1, "segment": [70.0, 120.0]},  # downvoted
        {"category": "selfpromo", "actionType": "skip", "votes": 0, "segment": [130.0, 145.0]},
        {"category": "interaction", "actionType": "skip", "votes": 3, "segment": [150.0, 158.0]},
        {"category": "outro", "actionType": "mute", "votes": 1, "segment": [200.0, 220.0]},  # not skip
        {"category": "intro", "actionType": "skip", "votes": 0, "segment": [0.0, 12.0]},
    ]
    parsed = enrich_metadata.segments_by_category_from_api(raw)
    assert parsed["sponsor"] == [{"start": 10.0, "end": 50.0}]
    assert parsed["selfpromo"] == [{"start": 130.0, "end": 145.0}]
    assert parsed["interaction"] == [{"start": 150.0, "end": 158.0}]
    assert parsed["intro"] == [{"start": 0.0, "end": 12.0}]
    assert parsed["outro"] == []
