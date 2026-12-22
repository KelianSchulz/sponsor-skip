from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import plistlib
import re
import signal
import subprocess
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
TOOLS_DIR = ROOT_DIR / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import json_store_detector  # noqa: E402
import safari_companion  # noqa: E402

STOCK_PYTHON = Path("/usr/bin/python3")


def _make_snippet(text: str, start: float, duration: float = 3.8) -> dict:
    return {"text": text, "start": start, "duration": duration}


def _english_snippets() -> list[dict]:
    lines = [
        ("Welcome back to the channel where we build a custom wooden desk.", 0.0),
        ("First we measure the oak boards and cut them to exact length.", 4.0),
        ("Before we sand the tabletop I want to tell you about today's sponsor.", 100.0),
        ("This video is sponsored by NordVPN, the best VPN for staying safe online.", 104.0),
        ("Whether you travel or work from coffee shops NordVPN encrypts your connection.", 108.0),
        ("Go to nordvpn.com/woodwork or click the link in the description below.", 112.0),
        ("Use my promo code WOODWORK to get 70% off a two year plan plus four free months.", 116.0),
        ("Thanks again to NordVPN for sponsoring today's video.", 120.0),
        ("Now let's get back to the build and start sanding.", 126.0),
    ]
    snippets = []
    for text, start in lines:
        snippets.append(_make_snippet(text, start))
    return snippets


def _german_snippets() -> list[dict]:
    lines = [
        ("Hallo und herzlich willkommen zu einem neuen Video auf diesem Kanal.", 0.0),
        ("Heute schauen wir uns die neue Grafikkarte im Benchmark Vergleich an.", 4.0),
        ("Bevor wir zu den Ergebnissen kommen, ein kurzer Hinweis zu unserem Sponsor.", 80.0),
        ("Dieses Video wird gesponsert von NordVPN, unserem heutigen Werbepartner.", 84.0),
        ("Mit NordVPN schützt ihr eure Daten im öffentlichen WLAN ganz einfach per Klick.", 88.0),
        ("Klickt dafür einfach auf den Link unten in der Videobeschreibung.", 92.0),
        ("Mit meinem Rabattcode TECHDE bekommt ihr 70 Prozent Rabatt und vier Monate gratis.", 96.0),
        ("Vielen Dank an NordVPN fürs Sponsern dieses Videos. Werbung Ende.", 100.0),
        ("Kommen wir jetzt direkt zu den ersten Messwerten im Spieltest.", 108.0),
    ]
    snippets = []
    for text, start in lines:
        snippets.append(_make_snippet(text, start))
    return snippets


def _spanish_snippets() -> list[dict]:
    lines = [
        ("Hola amigos, bienvenidos al canal hoy vamos a cocinar pasta.", 0.0),
        ("Este video es sponsored by CocinaPro para todos los chefs.", 50.0),
        ("Usa promo code CHEF20 en el link in the description.", 64.0),
        ("Ahora seguimos cortando los tomates frescos para la salsa.", 76.0),
    ]
    snippets = []
    for text, start in lines:
        snippets.append(_make_snippet(text, start, duration=3.5))
    return snippets


def _completed(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=["/usr/bin/osascript", "-"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def test_build_safari_bundle_replaces_all_markers_and_size_is_compact():
    bundle = safari_companion.build_safari_bundle()
    assert safari_companion.MARKER_CSS_JSON not in bundle
    assert safari_companion.MARKER_TRANSCRIPT_JS not in bundle
    assert safari_companion.MARKER_PAGE_BRIDGE_JS not in bundle
    assert safari_companion.MARKER_CONTENT_JS not in bundle
    assert ".sponsor-skip-button" in bundle
    assert "window.__SPONSOR_SKIP_SAFARI__" in bundle
    assert len(bundle.encode("utf-8")) < 200 * 1024


def test_handle_tab_requests_en_de_fallback_and_sqlite_cache(monkeypatch, tmp_path):
    db_path = tmp_path / "safari-cache.sqlite3"

    # 1. EN -> ml-v9
    en_deliveries = safari_companion.handle_tab_requests(
        [
            {
                "requestId": 1,
                "cacheKey": "tx:vidEN:en",
                "type": "detectSegmentsFromTranscript",
                "videoId": "vidEN",
                "language": "en",
                "snippets": _english_snippets(),
                "chapters": [],
                "videoDuration": 600.0,
            }
        ],
        use_cache=True,
        db_path=db_path,
    )
    assert len(en_deliveries) == 1
    assert en_deliveries[0]["requestId"] == 1
    assert en_deliveries[0]["cacheKey"] == "tx:vidEN:en"
    en_resp = en_deliveries[0]["response"]
    assert en_resp["ok"] is True
    assert en_resp["method"] == "ml-v9"
    assert en_resp["cached"] is False
    assert len(en_resp["segments"]) >= 1

    # 2. DE -> ml-de-v8
    de_deliveries = safari_companion.handle_tab_requests(
        [
            {
                "requestId": 2,
                "cacheKey": "tx:vidDE:de",
                "type": "detectSegmentsFromTranscript",
                "videoId": "vidDE",
                "language": "de-DE",
                "snippets": _german_snippets(),
                "chapters": [],
                "videoDuration": 400.0,
            }
        ],
        use_cache=True,
        db_path=db_path,
    )
    de_resp = de_deliveries[0]["response"]
    assert de_resp["ok"] is True
    assert de_resp["method"] == "ml-de-v8"
    assert len(de_resp["segments"]) >= 1

    # 3. Other language -> keyword-v8
    es_deliveries = safari_companion.handle_tab_requests(
        [
            {
                "requestId": 3,
                "cacheKey": "tx:vidES:es",
                "type": "detectSegmentsFromTranscript",
                "videoId": "vidES",
                "language": "es",
                "snippets": _spanish_snippets(),
                "chapters": [],
                "videoDuration": 200.0,
            }
        ],
        use_cache=True,
        db_path=db_path,
    )
    es_resp = es_deliveries[0]["response"]
    assert es_resp["ok"] is True
    assert es_resp["method"] == "keyword-v8"
    assert len(es_resp["segments"]) == 1

    # 4. Cache hit: detector must NOT be called a second time.
    call_count = 0
    original_detect = json_store_detector.detect_with_method

    def counting_detect(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return original_detect(*args, **kwargs)

    monkeypatch.setattr(json_store_detector, "detect_with_method", counting_detect)

    cached_deliveries = safari_companion.handle_tab_requests(
        [
            {
                "requestId": 4,
                "cacheKey": "tx:vidEN:en",
                "type": "detectSegmentsFromTranscript",
                "videoId": "vidEN",
                "language": "en",
                "snippets": _english_snippets(),
                "chapters": [],
                "videoDuration": 600.0,
            }
        ],
        use_cache=True,
        db_path=db_path,
    )
    assert call_count == 0
    assert cached_deliveries[0]["response"]["cached"] is True
    assert cached_deliveries[0]["response"]["segments"] == en_resp["segments"]

    # 5. --no-cache bypasses cache and invokes detector again.
    uncached_deliveries = safari_companion.handle_tab_requests(
        [
            {
                "requestId": 5,
                "cacheKey": "tx:vidEN:en",
                "type": "detectSegmentsFromTranscript",
                "videoId": "vidEN",
                "language": "en",
                "snippets": _english_snippets(),
                "chapters": [],
                "videoDuration": 600.0,
            }
        ],
        use_cache=False,
        db_path=db_path,
    )
    assert call_count == 1
    assert uncached_deliveries[0]["response"]["cached"] is False


def test_handle_tab_requests_get_segments_cache_and_fallback(monkeypatch, tmp_path):
    db_path = tmp_path / "get-segments-cache.sqlite3"

    # Populate cache via detectSegmentsFromTranscript first.
    first = safari_companion.handle_tab_requests(
        [
            {
                "requestId": 10,
                "cacheKey": "tx:cachedVid:en",
                "type": "detectSegmentsFromTranscript",
                "videoId": "cachedVid",
                "language": "en",
                "snippets": _english_snippets(),
            }
        ],
        use_cache=True,
        db_path=db_path,
    )
    expected_segments = first[0]["response"]["segments"]

    # getSegments hits SQLite cache using saved language.
    hit = safari_companion.handle_tab_requests(
        [{"requestId": 11, "cacheKey": "id:cachedVid", "type": "getSegments", "videoId": "cachedVid"}],
        use_cache=True,
        db_path=db_path,
    )
    assert hit[0]["response"]["ok"] is True
    assert hit[0]["response"]["cached"] is True
    assert hit[0]["response"]["segments"] == expected_segments

    # When transcript module is unavailable, cache miss returns clean error.
    monkeypatch.setattr(safari_companion, "transcript", None)
    miss = safari_companion.handle_tab_requests(
        [{"requestId": 12, "cacheKey": "id:missingVid", "type": "getSegments", "videoId": "missingVid"}],
        use_cache=True,
        db_path=db_path,
    )
    assert miss[0]["response"] == {"ok": False, "error": "Captions unavailable"}

    # When transcript module is available, getSegments fetches and detects.
    class FakeTranscriptModule:
        @staticmethod
        def fetch_transcript(video_id):
            assert video_id == "fetchedVid"
            return {"language": "de", "snippets": _german_snippets()}

    monkeypatch.setattr(safari_companion, "transcript", FakeTranscriptModule)
    fetched = safari_companion.handle_tab_requests(
        [{"requestId": 13, "cacheKey": "id:fetchedVid", "type": "getSegments", "videoId": "fetchedVid"}],
        use_cache=True,
        db_path=db_path,
    )
    assert fetched[0]["response"]["ok"] is True
    assert fetched[0]["response"]["method"] == "ml-de-v8"
    assert len(fetched[0]["response"]["segments"]) >= 1


def test_parse_poll_output_and_classify_osascript_error():
    assert safari_companion.parse_poll_output("") == ("no_youtube", [])
    assert safari_companion.parse_poll_output("NO_YOUTUBE\n") == ("no_youtube", [])
    assert safari_companion.parse_poll_output("HAS_YOUTUBE_IDLE\n") == ("idle", [])

    poll_stdout = (
        "101\t2\thttps://www.youtube.com/watch?v=abc123\tNEEDS_INJECT\n"
        "101\t3\thttps://www.youtube.com/watch?v=def456\tIDLE\n"
        '202\t1\thttps://www.youtube.com/watch?v=xyz789\t{"requests":[],"events":[]}\n'
    )
    state, rows = safari_companion.parse_poll_output(poll_stdout)
    assert state == "active"
    assert len(rows) == 2
    assert rows[0] == {
        "window_id": 101,
        "tab_index": 2,
        "url": "https://www.youtube.com/watch?v=abc123",
        "result": "NEEDS_INJECT",
    }
    assert rows[1]["window_id"] == 202
    assert rows[1]["tab_index"] == 1

    assert (
        safari_companion.classify_osascript_error(
            "Safari got an error: You must enable 'Allow JavaScript from Apple Events' in Safari's Develop menu."
        )
        == "apple_events_js_disabled"
    )
    assert (
        safari_companion.classify_osascript_error(
            "Safari hat einen Fehler erhalten: Bitte 'JavaScript von Apple-Events erlauben' aktivieren."
        )
        == "apple_events_js_disabled"
    )
    assert (
        safari_companion.classify_osascript_error(
            "execution error: Not authorized to send Apple events to Safari. (-1743)"
        )
        == "automation_denied"
    )
    assert safari_companion.classify_osascript_error("some random error") == "other"

    en_de_help = safari_companion.format_permission_help("apple_events_js_disabled")
    assert "JavaScript von Apple-Events erlauben" in en_de_help
    assert "Allow JavaScript from Apple Events" in en_de_help
    auto_help = safari_companion.format_permission_help("automation_denied")
    assert "-1743" in auto_help


def test_run_cycle_safari_closed_makes_zero_osascript_calls(monkeypatch):
    osascript_calls = []
    monkeypatch.setattr(safari_companion, "is_safari_running", lambda: False)
    monkeypatch.setattr(
        safari_companion,
        "run_osascript",
        lambda *args, **kwargs: osascript_calls.append((args, kwargs)),
    )

    result = safari_companion.run_cycle("/*bundle*/", log_fn=None)
    assert result["state"] == "safari_closed"
    assert osascript_calls == []


def test_run_cycle_injects_delivers_and_classifies_permissions(monkeypatch, tmp_path):
    db_path = tmp_path / "cycle.sqlite3"
    monkeypatch.setattr(safari_companion, "is_safari_running", lambda: True)

    # Case 1: NEEDS_INJECT -> runs INJECT_APPLESCRIPT with bundle
    calls = []

    def fake_inject_osascript(script, args=None, timeout=10.0):
        calls.append((script, args))
        if script == safari_companion.POLL_APPLESCRIPT:
            return _completed(stdout="42\t1\thttps://www.youtube.com/watch?v=Wtg_dseSNeU\tNEEDS_INJECT\n")
        assert script == safari_companion.INJECT_APPLESCRIPT
        assert args == ["42", "1", "TEST_BUNDLE_JS"]
        return _completed(stdout="INJECTED\n")

    monkeypatch.setattr(safari_companion, "run_osascript", fake_inject_osascript)
    res_inject = safari_companion.run_cycle("TEST_BUNDLE_JS", use_cache=True, db_path=db_path, log_fn=None)
    assert res_inject["state"] == "active"
    assert res_inject["injected"] == 1
    assert res_inject["delivered"] == 0
    assert len(calls) == 2

    # Case 2: JSON request -> decodes base64 delivery and verifies detected segments
    delivered_js_calls = []
    tab_payload = json.dumps(
        {
            "requests": [
                {
                    "requestId": 7,
                    "cacheKey": "tx:Wtg_dseSNeU:en",
                    "type": "detectSegmentsFromTranscript",
                    "videoId": "Wtg_dseSNeU",
                    "language": "en",
                    "snippets": _english_snippets(),
                    "chapters": [],
                    "videoDuration": 600.0,
                }
            ],
            "events": [{"videoId": "Wtg_dseSNeU", "status": "loading", "method": None, "segments": []}],
        }
    )

    def fake_deliver_osascript(script, args=None, timeout=10.0):
        if script == safari_companion.POLL_APPLESCRIPT:
            return _completed(stdout=f"42\t1\thttps://www.youtube.com/watch?v=Wtg_dseSNeU\t{tab_payload}\n")
        assert script == safari_companion.DELIVER_APPLESCRIPT
        assert args[0] == "42"
        assert args[1] == "1"
        delivered_js_calls.append(args[2])
        return _completed(stdout="DELIVERED:1\n")

    monkeypatch.setattr(safari_companion, "run_osascript", fake_deliver_osascript)
    res_deliver = safari_companion.run_cycle("TEST_BUNDLE_JS", use_cache=True, db_path=db_path, log_fn=None)
    assert res_deliver["state"] == "active"
    assert res_deliver["delivered"] == 1
    assert len(delivered_js_calls) == 1

    match = re.search(r'\.deliver\("([A-Za-z0-9+/=]+)"\)', delivered_js_calls[0])
    assert match is not None
    decoded = json.loads(base64.b64decode(match.group(1)).decode("utf-8"))
    assert len(decoded["deliveries"]) == 1
    item = decoded["deliveries"][0]
    assert item["requestId"] == 7
    assert item["cacheKey"] == "tx:Wtg_dseSNeU:en"
    assert item["response"]["ok"] is True
    assert item["response"]["method"] == "ml-v9"
    assert len(item["response"]["segments"]) >= 1

    # Case 3: Permission error classified cleanly
    monkeypatch.setattr(
        safari_companion,
        "run_osascript",
        lambda script, args=None, timeout=10.0: _completed(
            returncode=1,
            stderr="Safari got an error: Allow JavaScript from Apple Events is disabled.",
        ),
    )
    res_perm = safari_companion.run_cycle("TEST_BUNDLE_JS", log_fn=None)
    assert res_perm["state"] == "permission_error"
    assert res_perm["error_kind"] == "apple_events_js_disabled"


def test_launchd_plist_install_status_and_uninstall_in_tmp_path(tmp_path):
    plist_path = tmp_path / "LaunchAgents" / (safari_companion.LAUNCH_AGENT_LABEL + ".plist")
    log_path = tmp_path / "Logs" / "SponsorSkip-Safari.log"

    plist_bytes = safari_companion.generate_launchd_plist(
        python_executable="/usr/bin/python3",
        script_path=ROOT_DIR / "tools" / "safari_companion.py",
        log_path=log_path,
    )
    parsed = plistlib.loads(plist_bytes)
    assert parsed["Label"] == safari_companion.LAUNCH_AGENT_LABEL
    assert parsed["ProgramArguments"] == [
        "/usr/bin/python3",
        str((ROOT_DIR / "tools" / "safari_companion.py").resolve()),
    ]
    assert parsed["WorkingDirectory"] == str(ROOT_DIR)
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] == {"SuccessfulExit": False}
    assert parsed["StandardOutPath"] == str(log_path)
    assert parsed["StandardErrorPath"] == str(log_path)

    installed_path = safari_companion.install_autostart(
        plist_path=plist_path,
        python_executable="/usr/bin/python3",
        script_path=ROOT_DIR / "tools" / "safari_companion.py",
        log_path=log_path,
        run_launchctl=False,
    )
    assert installed_path == plist_path
    assert plist_path.exists()

    status = safari_companion.autostart_status(plist_path=plist_path, run_launchctl=False)
    assert status["installed"] is True
    assert status["loaded"] is False

    assert safari_companion.uninstall_autostart(plist_path=plist_path, run_launchctl=False) is True
    assert not plist_path.exists()
    assert safari_companion.uninstall_autostart(plist_path=plist_path, run_launchctl=False) is False


def test_stock_macos_python3_doctor_check_passes():
    if not STOCK_PYTHON.exists():
        pytest.skip("/usr/bin/python3 not available")

    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    proc = subprocess.run(
        [
            str(STOCK_PYTHON),
            str(ROOT_DIR / "tools" / "safari_companion.py"),
            "--check",
            "--skip-safari-ipc",
        ],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stock python --check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ml-v9" in proc.stdout
    assert "ml-de-v8" in proc.stdout
    assert "Safari JS bundle built" in proc.stdout


def test_parse_poll_output_preserves_unicode_line_separators_and_safari_closed():
    assert safari_companion.parse_poll_output("SAFARI_CLOSED\n") == ("safari_closed", [])

    # All AppleScripts must guard against auto-launching Safari when it is not running.
    for script in (
        safari_companion.POLL_APPLESCRIPT,
        safari_companion.INJECT_APPLESCRIPT,
        safari_companion.DELIVER_APPLESCRIPT,
    ):
        assert 'if application "Safari" is not running then' in script

    payload_obj = {
        "requests": [
            {
                "requestId": 1,
                "type": "detectSegmentsFromTranscript",
                "videoId": "vidSep",
                "language": "en",
                "snippets": [
                    {"text": "Hello\u2028world\u2029next\u0085line", "start": 0.0, "duration": 3.0},
                ],
                "chapters": [{"title": "Intro\u2028Chapter", "start": 0.0, "end": 10.0}],
            }
        ],
        "events": [],
    }
    raw_json = json.dumps(payload_obj, ensure_ascii=False)
    poll_stdout = (
        f"101\t2\thttps://www.youtube.com/watch?v=vidSep\t{raw_json}\r\n"
        "101\t3\thttps://www.youtube.com/watch?v=other\tNEEDS_INJECT\n"
    )
    state, rows = safari_companion.parse_poll_output(poll_stdout)
    assert state == "active"
    assert len(rows) == 2
    parsed = json.loads(rows[0]["result"])
    assert parsed["requests"][0]["snippets"][0]["text"] == "Hello\u2028world\u2029next\u0085line"
    assert parsed["requests"][0]["chapters"][0]["title"] == "Intro\u2028Chapter"
    assert rows[1]["result"] == "NEEDS_INJECT"


def test_run_cycle_rechecks_safari_running_before_inject_and_deliver(monkeypatch, tmp_path):
    db_path = tmp_path / "mid-cycle.sqlite3"

    # Case 1: Safari quits between POLL_APPLESCRIPT and INJECT_APPLESCRIPT.
    running_states = iter([True, False])
    called_scripts = []
    monkeypatch.setattr(safari_companion, "is_safari_running", lambda: next(running_states))

    def fake_osascript_inject(script, args=None, timeout=10.0):
        called_scripts.append(script)
        assert script == safari_companion.POLL_APPLESCRIPT
        return _completed(stdout="42\t1\thttps://www.youtube.com/watch?v=abc\tNEEDS_INJECT\n")

    monkeypatch.setattr(safari_companion, "run_osascript", fake_osascript_inject)
    res_inject = safari_companion.run_cycle("BUNDLE", use_cache=True, db_path=db_path, log_fn=None)
    assert res_inject["state"] == "safari_closed"
    assert res_inject["injected"] == 0
    assert called_scripts == [safari_companion.POLL_APPLESCRIPT]

    # Case 2: Safari quits during handle_tab_requests() before DELIVER_APPLESCRIPT.
    running_states_deliver = iter([True, False])
    called_scripts_deliver = []
    monkeypatch.setattr(safari_companion, "is_safari_running", lambda: next(running_states_deliver))

    tab_payload = json.dumps(
        {
            "requests": [
                {
                    "requestId": 9,
                    "cacheKey": "tx:Wtg_dseSNeU:en",
                    "type": "detectSegmentsFromTranscript",
                    "videoId": "Wtg_dseSNeU",
                    "language": "en",
                    "snippets": _english_snippets(),
                    "chapters": [],
                    "videoDuration": 600.0,
                }
            ],
            "events": [],
        }
    )

    def fake_osascript_deliver(script, args=None, timeout=10.0):
        called_scripts_deliver.append(script)
        assert script == safari_companion.POLL_APPLESCRIPT
        return _completed(stdout=f"42\t1\thttps://www.youtube.com/watch?v=Wtg_dseSNeU\t{tab_payload}\n")

    monkeypatch.setattr(safari_companion, "run_osascript", fake_osascript_deliver)
    res_deliver = safari_companion.run_cycle("BUNDLE", use_cache=True, db_path=db_path, log_fn=None)
    assert res_deliver["state"] == "safari_closed"
    assert res_deliver["delivered"] == 0
    assert called_scripts_deliver == [safari_companion.POLL_APPLESCRIPT]

    # Case 3: AppleScript guard returns SAFARI_CLOSED on deliver (TOCTOU fallback).
    monkeypatch.setattr(safari_companion, "is_safari_running", lambda: True)

    def fake_osascript_toctou(script, args=None, timeout=10.0):
        if script == safari_companion.POLL_APPLESCRIPT:
            return _completed(stdout=f"42\t1\thttps://www.youtube.com/watch?v=Wtg_dseSNeU\t{tab_payload}\n")
        return _completed(stdout="SAFARI_CLOSED\n")

    monkeypatch.setattr(safari_companion, "run_osascript", fake_osascript_toctou)
    res_toctou = safari_companion.run_cycle("BUNDLE", use_cache=True, db_path=db_path, log_fn=None)
    assert res_toctou["state"] == "safari_closed"
    assert res_toctou["delivered"] == 0


def test_run_cycle_handles_1743_automation_denied_across_stages(monkeypatch, tmp_path):
    db_path = tmp_path / "perm1743.sqlite3"
    monkeypatch.setattr(safari_companion, "is_safari_running", lambda: True)
    err_1743 = "execution error: Not authorized to send Apple events to Safari. (-1743)"

    # Poll stage
    monkeypatch.setattr(
        safari_companion,
        "run_osascript",
        lambda script, args=None, timeout=10.0: _completed(returncode=1, stderr=err_1743),
    )
    res_poll = safari_companion.run_cycle("BUNDLE", db_path=db_path, log_fn=None)
    assert res_poll["state"] == "permission_error"
    assert res_poll["error_kind"] == "automation_denied"

    # Inject stage
    def fail_on_inject(script, args=None, timeout=10.0):
        if script == safari_companion.POLL_APPLESCRIPT:
            return _completed(stdout="1\t1\thttps://www.youtube.com/watch?v=abc\tNEEDS_INJECT\n")
        return _completed(returncode=1, stderr=err_1743)

    monkeypatch.setattr(safari_companion, "run_osascript", fail_on_inject)
    res_inject = safari_companion.run_cycle("BUNDLE", db_path=db_path, log_fn=None)
    assert res_inject["state"] == "permission_error"
    assert res_inject["error_kind"] == "automation_denied"

    # Deliver stage
    tab_payload = json.dumps(
        {
            "requests": [
                {
                    "requestId": 1,
                    "cacheKey": "tx:vid1:en",
                    "type": "detectSegmentsFromTranscript",
                    "videoId": "vid1",
                    "language": "en",
                    "snippets": _english_snippets(),
                }
            ],
            "events": [],
        }
    )

    def fail_on_deliver(script, args=None, timeout=10.0):
        if script == safari_companion.POLL_APPLESCRIPT:
            return _completed(stdout=f"1\t1\thttps://www.youtube.com/watch?v=vid1\t{tab_payload}\n")
        return _completed(returncode=1, stderr=err_1743)

    monkeypatch.setattr(safari_companion, "run_osascript", fail_on_deliver)
    res_deliver = safari_companion.run_cycle("BUNDLE", db_path=db_path, log_fn=None)
    assert res_deliver["state"] == "permission_error"
    assert res_deliver["error_kind"] == "automation_denied"


def test_daemon_loop_permission_throttling_tracks_error_kind_and_resets_on_recovery(monkeypatch, capsys):
    handlers = {}
    clock = {"now": 100.0}

    def fake_signal(signum, handler):
        handlers[signum] = handler

    def fake_monotonic():
        return clock["now"]

    def fake_sleep(dt):
        clock["now"] += dt

    cycle_plan = [
        # t=100.0: first -1743 -> logs automation_denied
        (0.0, {"state": "permission_error", "injected": 0, "delivered": 0, "error_kind": "automation_denied", "stderr": "-1743"}),
        # t=102.5: repeated -1743 within 60s -> suppressed
        (0.0, {"state": "permission_error", "injected": 0, "delivered": 0, "error_kind": "automation_denied", "stderr": "-1743"}),
        # t=105.0: user grants Automation, immediately hits Apple Events JS disabled -> must NOT be suppressed
        (0.0, {"state": "permission_error", "injected": 0, "delivered": 0, "error_kind": "apple_events_js_disabled", "stderr": "js"}),
        # t=107.5: repeated Apple Events JS disabled within 60s -> suppressed
        (0.0, {"state": "permission_error", "injected": 0, "delivered": 0, "error_kind": "apple_events_js_disabled", "stderr": "js"}),
        # t=170.0 (+60s jump): repeated Apple Events JS disabled after >= 60s -> logs again
        (60.0, {"state": "permission_error", "injected": 0, "delivered": 0, "error_kind": "apple_events_js_disabled", "stderr": "js"}),
        # t=172.5: recovery (idle) -> resets permission throttle
        (0.0, {"state": "idle", "injected": 0, "delivered": 0, "error_kind": None, "stderr": ""}),
        # t=172.6: Apple Events JS disabled again within 60s after recovery -> logs immediately
        (0.0, {"state": "permission_error", "injected": 0, "delivered": 0, "error_kind": "apple_events_js_disabled", "stderr": "js"}),
    ]
    idx = {"i": 0}

    def fake_run_cycle(*args, **kwargs):
        i = idx["i"]
        idx["i"] += 1
        jump, result = cycle_plan[i]
        clock["now"] += jump
        if idx["i"] >= len(cycle_plan):
            handlers[signal.SIGINT](signal.SIGINT, None)
        return result

    monkeypatch.setattr(safari_companion.signal, "signal", fake_signal)
    monkeypatch.setattr(safari_companion.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(safari_companion.time, "sleep", fake_sleep)
    monkeypatch.setattr(safari_companion, "build_safari_bundle", lambda: "/*bundle*/")
    monkeypatch.setattr(safari_companion, "run_cycle", fake_run_cycle)

    rc = safari_companion.main(["--interval", "0.1"])
    assert rc == 0

    err = capsys.readouterr().err
    assert err.count("error -1743") == 1
    assert err.count("Allow JavaScript from Apple Events") == 3


def test_install_autostart_handles_launchctl_fallback_and_failure(monkeypatch, tmp_path, capsys):
    plist_path = tmp_path / "LaunchAgents" / (safari_companion.LAUNCH_AGENT_LABEL + ".plist")
    log_path = tmp_path / "Logs" / "SponsorSkip-Safari.log"

    # Case 1: bootstrap fails, fallback load -w succeeds -> returns plist_path
    def launchctl_fallback_ok(cmd, **kwargs):
        if cmd[1] == "bootout":
            return subprocess.CompletedProcess(cmd, 3, "", "not loaded")
        if cmd[1] == "bootstrap":
            return subprocess.CompletedProcess(cmd, 5, "", "Bootstrap failed: 5")
        if cmd[1] == "load":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(f"Unexpected launchctl command: {cmd}")

    monkeypatch.setattr(safari_companion.subprocess, "run", launchctl_fallback_ok)
    installed = safari_companion.install_autostart(
        plist_path=plist_path,
        python_executable="/usr/bin/python3",
        script_path=ROOT_DIR / "tools" / "safari_companion.py",
        log_path=log_path,
        run_launchctl=True,
    )
    assert installed == plist_path
    assert plist_path.exists()

    # Case 2: both bootstrap and load -w fail -> raises RuntimeError with stderr and exit codes
    def launchctl_both_fail(cmd, **kwargs):
        if cmd[1] == "bootout":
            return subprocess.CompletedProcess(cmd, 3, "", "not loaded")
        if cmd[1] == "bootstrap":
            return subprocess.CompletedProcess(cmd, 5, "", "Bootstrap failed: 5: Input/output error")
        if cmd[1] == "load":
            return subprocess.CompletedProcess(cmd, 1, "", "Load failed: 1: Operation not permitted")
        raise AssertionError(f"Unexpected launchctl command: {cmd}")

    monkeypatch.setattr(safari_companion.subprocess, "run", launchctl_both_fail)
    with pytest.raises(RuntimeError) as exc_info:
        safari_companion.install_autostart(
            plist_path=plist_path,
            python_executable="/usr/bin/python3",
            script_path=ROOT_DIR / "tools" / "safari_companion.py",
            log_path=log_path,
            run_launchctl=True,
        )
    msg = str(exc_info.value)
    assert "bootstrap exit 5" in msg
    assert "Input/output error" in msg
    assert "load -w exit 1" in msg
    assert "Operation not permitted" in msg

    # Case 3: CLI --install-autostart prints stderr and exits non-zero on failure
    monkeypatch.setattr(
        safari_companion,
        "install_autostart",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("launchctl bootstrap failed")),
    )
    rc = safari_companion.main(["--install-autostart"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "Failed to install LaunchAgent: launchctl bootstrap failed" in captured.err
    assert captured.out == ""
