"""Unit tests for safari/sponsor_skip_safari.py.

Safari is replaced by FakeBridge, so these tests never send Apple Events and never
contact YouTube.
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
import subprocess
import sys

import pytest

SAFARI_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = SAFARI_DIR.parent
if str(SAFARI_DIR) not in sys.path:
    sys.path.insert(0, str(SAFARI_DIR))

import sponsor_skip_safari as companion_module  # noqa: E402

WATCH_URL_1 = "https://www.youtube.com/watch?v=Wtg_dseSNeU"
WATCH_URL_2 = "https://www.youtube.com/watch?v=4hn9dT5q-O8"


def _snippets(lines: list[tuple[str, float]]) -> list[dict]:
    snippets = []
    for text, start in lines:
        snippets.append({"text": text, "start": start, "duration": 3.8})
    return snippets


ENGLISH = _snippets(companion_module.EN_SELF_TEST)
GERMAN = _snippets(companion_module.DE_SELF_TEST)


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FakeBridge:
    """Pretends to be Safari. `windows` is what "list" returns; `page_answers`
    maps a tab URL to a list of answers for the next POLL_JS calls."""

    def __init__(self):
        self.running = True
        self.windows = []
        self.page_answers = {}
        self.calls = []
        self.list_error = None
        self.closed = False

    def request(self, command: dict, timeout: float = 20.0) -> dict:
        self.calls.append(command)
        if not self.running:
            return {"ok": True, "running": False}
        if command["op"] == "list":
            if self.list_error is not None:
                return self.list_error
            return {"ok": True, "running": True, "windows": self.windows}
        code = command["code"]
        if code == companion_module.POLL_JS:
            queue = self.page_answers.get(command["url"]) or ["IDLE"]
            answer = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(answer, dict):
                return answer
            return {"ok": True, "running": True, "result": answer}
        if code.startswith("window.__SPONSOR_SKIP_SAFARI__ && window.__SPONSOR_SKIP_SAFARI__.deliver"):
            return {"ok": True, "running": True, "result": "DELIVERED:1"}
        return {"ok": True, "running": True, "result": "INJECTED"}

    def close(self) -> None:
        self.closed = True

    def js_calls(self) -> list[dict]:
        result = []
        for call in self.calls:
            if call["op"] == "js":
                result.append(call)
        return result

    def injections(self) -> list[dict]:
        result = []
        for call in self.js_calls():
            if call["code"] == "BUNDLE":
                result.append(call)
        return result


def make_companion(tmp_path, bridge=None):
    if bridge is None:
        bridge = FakeBridge()
    clock = FakeClock()
    companion = companion_module.Companion(
        bridge, "BUNDLE", use_cache=True, db_path=tmp_path / "cache.sqlite3", clock=clock
    )
    return companion, bridge, clock


def decode_delivery(code: str) -> dict:
    encoded = code.split('deliver("', 1)[1].rsplit('")', 1)[0]
    return json.loads(base64.b64decode(encoded).decode("utf-8"))


# --- bundle and detection -------------------------------------------------


def test_bundle_contains_unmodified_extension_files_and_no_markers():
    bundle = companion_module.build_safari_bundle()
    for marker in (
        companion_module.MARKER_CSS_JSON,
        companion_module.MARKER_TRANSCRIPT_JS,
        companion_module.MARKER_PAGE_BRIDGE_JS,
        companion_module.MARKER_CONTENT_JS,
    ):
        assert marker not in bundle
    for name in ("content.js", "transcript.js", "page_bridge.js"):
        source = (ROOT_DIR / "extension" / name).read_text(encoding="utf-8")
        assert source in bundle
    assert len(bundle.encode("utf-8")) < 200 * 1024


def test_detection_uses_same_methods_as_chrome_and_caches(tmp_path):
    db_path = tmp_path / "cache.sqlite3"
    requests = [
        {"requestId": 1, "cacheKey": "tx:enVideo0001:en", "type": "detectSegmentsFromTranscript",
         "videoId": "enVideo0001", "language": "en", "snippets": ENGLISH, "videoDuration": 600.0},
        {"requestId": 2, "cacheKey": "tx:deVideo0001:de", "type": "detectSegmentsFromTranscript",
         "videoId": "deVideo0001", "language": "de", "snippets": GERMAN, "videoDuration": 400.0},
        {"requestId": 3, "cacheKey": "tx:frVideo0001:fr", "type": "detectSegmentsFromTranscript",
         "videoId": "frVideo0001", "language": "fr", "snippets": ENGLISH, "videoDuration": 600.0},
    ]
    deliveries = companion_module.handle_tab_requests(requests, use_cache=True, db_path=db_path)
    methods = []
    for delivery in deliveries:
        assert delivery["response"]["ok"] is True
        methods.append(delivery["response"]["method"])
    assert methods[0] == "ml-v9"
    assert methods[1] == "ml-de-v8"
    assert methods[2].startswith("keyword")
    assert deliveries[0]["response"]["segments"]
    assert deliveries[1]["response"]["segments"]

    again = companion_module.handle_tab_requests(requests[:1], use_cache=True, db_path=db_path)
    assert again[0]["response"]["cached"] is True
    assert again[0]["response"]["segments"] == deliveries[0]["response"]["segments"]


def test_detection_matches_store_detector_used_by_parity_tests(tmp_path):
    # The detector itself is parity-tested against detector.js in
    # backend/tests/test_json_store_detector.py; here we make sure the companion
    # passes chapters and duration through unchanged.
    chapters = [{"title": "Sponsor", "start": 100.0}, {"title": "Build", "start": 126.0}]
    request = {"requestId": 1, "cacheKey": "k", "type": "detectSegmentsFromTranscript", "videoId": "xVideo00001",
               "language": "en", "snippets": ENGLISH, "chapters": chapters, "videoDuration": 600.0}
    delivered = companion_module.handle_tab_requests([request], use_cache=False)[0]["response"]
    direct = companion_module.json_store_detector.detect_with_method(
        ENGLISH, "en", chapters=chapters, video_duration=600.0
    )
    assert delivered["segments"] == direct["segments"]
    assert delivered["method"] == direct["method"]


def test_get_segments_is_cache_only_and_never_fetches_youtube(tmp_path):
    db_path = tmp_path / "cache.sqlite3"
    miss = companion_module.handle_tab_requests(
        [{"requestId": 1, "cacheKey": "id:abcVideo001", "type": "getSegments", "videoId": "abcVideo001"}], db_path=db_path
    )
    assert miss[0]["response"] == {"ok": False, "error": "Captions unavailable"}

    companion_module.handle_tab_requests(
        [{"requestId": 2, "cacheKey": "tx:abcVideo001:en", "type": "detectSegmentsFromTranscript",
          "videoId": "abcVideo001", "language": "en", "snippets": ENGLISH, "videoDuration": 600.0}],
        db_path=db_path,
    )
    hit = companion_module.handle_tab_requests(
        [{"requestId": 3, "cacheKey": "id:abcVideo001", "type": "getSegments", "videoId": "abcVideo001"}], db_path=db_path
    )
    assert hit[0]["response"]["ok"] is True
    assert hit[0]["response"]["cached"] is True


def test_companion_source_has_no_network_code():
    source = (SAFARI_DIR / "sponsor_skip_safari.py").read_text(encoding="utf-8")
    for forbidden in ("urllib", "http.client", "requests", "socket", "youtube_transcript_api", "import transcript"):
        assert ("import " + forbidden) not in source and ("from " + forbidden) not in source


def test_unknown_request_type_and_crashing_request_do_not_stop_others(monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(companion_module, "_handle_detect_from_transcript", broken)
    deliveries = companion_module.handle_tab_requests(
        [{"requestId": 1, "type": "nope"}, {"requestId": 2, "type": "detectSegmentsFromTranscript"}, "garbage"]
    )
    assert len(deliveries) == 2
    assert deliveries[0]["response"]["ok"] is False
    assert deliveries[1]["response"] == {"ok": False, "error": "boom"}


def test_delivery_js_round_trips_unicode():
    deliveries = [{"requestId": 7, "cacheKey": "k", "response": {"ok": True, "text": "Grüße   \"quote\""}}]
    code = companion_module.encode_delivery_js(deliveries)
    assert " " not in code and "ü" not in code
    assert decode_delivery(code) == {"deliveries": deliveries}


# --- polling loop -----------------------------------------------------------


def test_safari_closed_costs_one_request_and_waits_longest(tmp_path):
    companion, bridge, _clock = make_companion(tmp_path)
    bridge.running = False
    assert companion.tick() == companion_module.INTERVAL_SAFARI_CLOSED
    assert len(bridge.calls) == 1


def test_non_youtube_tabs_are_never_touched(tmp_path):
    companion, bridge, _clock = make_companion(tmp_path)
    bridge.windows = [{"id": 1, "urls": ["https://example.com/", "https://m.youtube.com/watch?v=x", "favorites://"]}]
    assert companion.tick() == companion_module.INTERVAL_IDLE
    assert bridge.js_calls() == []


def test_new_tab_is_injected_once_and_then_polled_sparingly(tmp_path):
    companion, bridge, clock = make_companion(tmp_path)
    bridge.windows = [{"id": 5, "urls": [WATCH_URL_1]}]
    bridge.page_answers[WATCH_URL_1] = ["NEEDS_INJECT", "IDLE"]

    assert companion.tick() == companion_module.INTERVAL_HOT
    assert len(bridge.injections()) == 1
    assert bridge.injections()[0]["window"] == 5 and bridge.injections()[0]["tab"] == 1
    assert bridge.injections()[0]["url"] == WATCH_URL_1

    for _ in range(5):
        clock.now += 1.0
        companion.tick()
    assert len(bridge.injections()) == 1

    # After the hot phase the tab is only looked at by the slow sweep.
    clock.now += companion_module.HOT_SECONDS
    companion.tick()
    polls_before = len(bridge.js_calls())
    clock.now += 1.0
    assert companion.tick() == companion_module.INTERVAL_IDLE
    assert len(bridge.js_calls()) == polls_before


def test_request_is_detected_and_delivered_then_tab_cools_down(tmp_path):
    companion, bridge, clock = make_companion(tmp_path)
    bridge.windows = [{"id": 1, "urls": [WATCH_URL_1]}]
    page_request = {
        "requests": [{"requestId": 4, "cacheKey": "tx:Wtg_dseSNeU:en", "type": "detectSegmentsFromTranscript",
                      "videoId": "Wtg_dseSNeU", "language": "en", "snippets": ENGLISH, "videoDuration": 600.0}],
        "events": [{"videoId": "Wtg_dseSNeU", "status": "loading", "segments": []}],
    }
    ready = {"requests": [], "events": [{"videoId": "Wtg_dseSNeU", "status": "ready", "method": "ml-v9",
                                         "segments": [{"start": 100.0, "end": 126.0}]}]}
    bridge.page_answers[WATCH_URL_1] = [json.dumps(page_request), json.dumps(ready), "IDLE"]

    companion.tick()
    deliveries = []
    for call in bridge.js_calls():
        if "deliver(" in call["code"]:
            deliveries.append(decode_delivery(call["code"]))
    assert len(deliveries) == 1
    response = deliveries[0]["deliveries"][0]["response"]
    assert deliveries[0]["deliveries"][0]["requestId"] == 4
    assert response["ok"] is True and response["method"] == "ml-v9" and response["segments"]
    assert companion.stats["delivered"] == 1

    clock.now += 1.0
    companion.tick()  # reads the "ready" event -> tab is done
    assert companion.tick() == companion_module.INTERVAL_IDLE


def test_spa_navigation_to_next_video_makes_tab_hot_again_without_reinjecting(tmp_path):
    companion, bridge, clock = make_companion(tmp_path)
    bridge.windows = [{"id": 1, "urls": [WATCH_URL_1]}]
    bridge.page_answers[WATCH_URL_1] = ["NEEDS_INJECT", json.dumps({"requests": [], "events": [
        {"videoId": "Wtg_dseSNeU", "status": "ready", "segments": []}]})]
    companion.tick()
    clock.now += 1.0
    companion.tick()
    assert companion.tick() == companion_module.INTERVAL_IDLE

    # Same tab, new video: the bundle is still in the page (SPA), so poll says IDLE.
    bridge.windows = [{"id": 1, "urls": [WATCH_URL_2]}]
    bridge.page_answers[WATCH_URL_2] = ["IDLE"]
    clock.now += 3.0
    assert companion.tick() == companion_module.INTERVAL_HOT
    assert bridge.js_calls()[-1]["url"] == WATCH_URL_2
    assert len(bridge.injections()) == 1


def test_sweep_reinjects_after_page_reload_with_same_url(tmp_path):
    companion, bridge, clock = make_companion(tmp_path)
    bridge.windows = [{"id": 1, "urls": [WATCH_URL_1]}]
    bridge.page_answers[WATCH_URL_1] = ["NEEDS_INJECT", "IDLE"]
    companion.tick()
    clock.now += companion_module.HOT_SECONDS + 1
    companion.tick()
    # Reload: same URL, but the page lost our bundle.
    bridge.page_answers[WATCH_URL_1] = ["NEEDS_INJECT", "IDLE"]
    clock.now += companion_module.SWEEP_SECONDS
    companion.tick()
    assert len(bridge.injections()) == 2


def test_two_tabs_in_two_windows_and_closed_tab_is_forgotten(tmp_path):
    companion, bridge, clock = make_companion(tmp_path)
    bridge.windows = [{"id": 1, "urls": [WATCH_URL_1]}, {"id": 2, "urls": ["https://apple.com", WATCH_URL_2]}]
    bridge.page_answers[WATCH_URL_1] = ["NEEDS_INJECT", "IDLE"]
    bridge.page_answers[WATCH_URL_2] = ["NEEDS_INJECT", "IDLE"]
    companion.tick()
    targets = set()
    for call in bridge.injections():
        targets.add((call["window"], call["tab"]))
    assert targets == {(1, 1), (2, 2)}

    bridge.windows = [{"id": 1, "urls": [WATCH_URL_1]}]
    clock.now += 1.0
    companion.tick()
    assert set(companion.tabs.keys()) == {(1, 1)}


def test_loading_page_is_retried_quickly(tmp_path):
    companion, bridge, clock = make_companion(tmp_path)
    bridge.windows = [{"id": 1, "urls": [WATCH_URL_1]}]
    bridge.page_answers[WATCH_URL_1] = ["LOADING", "NEEDS_INJECT", "IDLE"]
    assert companion.tick() == companion_module.INTERVAL_HOT
    assert bridge.injections() == []
    clock.now += 1.0
    companion.tick()
    assert len(bridge.injections()) == 1


def test_tab_changed_answer_drops_the_tab_without_injecting(tmp_path):
    companion, bridge, _clock = make_companion(tmp_path)
    bridge.windows = [{"id": 1, "urls": [WATCH_URL_1]}]
    bridge.page_answers[WATCH_URL_1] = [{"ok": False, "kind": "tab_changed", "url": "https://apple.com"}]
    companion.tick()
    assert bridge.injections() == []
    assert companion.tabs == {}


def test_permission_errors_are_classified_and_logged_once_a_minute(tmp_path, caplog):
    companion, bridge, clock = make_companion(tmp_path)
    bridge.list_error = {"ok": False, "error": "Error: Not authorized to send Apple events to Safari.", "number": -1743}
    caplog.set_level(logging.WARNING, logger="sponsor_skip_safari")
    companion_module.logger.propagate = True
    try:
        assert companion.tick() == companion_module.INTERVAL_ERROR
        clock.now += 10
        companion.tick()
        assert caplog.text.count("error -1743") == 1
        clock.now += companion_module.PERMISSION_LOG_THROTTLE_SECONDS
        companion.tick()
        assert caplog.text.count("error -1743") == 2
    finally:
        companion_module.logger.propagate = False


def test_classify_bridge_error():
    classify = companion_module.classify_bridge_error
    assert classify({"error": "You must enable 'Allow JavaScript from Apple Events' in the Develop menu"}) == (
        "apple_events_js_disabled"
    )
    assert classify({"error": "Aktiviere „JavaScript von Apple-Events erlauben“"}) == "apple_events_js_disabled"
    assert classify({"error": "x", "number": -1743}) == "automation_denied"
    assert classify({"error": "bridge did not answer"}) == "other"


# --- real bridge process (with a fake osascript) ----------------------------

FAKE_BRIDGE = r"""
import json, sys, time
for line in sys.stdin:
    command = json.loads(line)
    if command.get("op") == "hang":
        time.sleep(30)
    print(json.dumps({"ok": True, "running": True, "echo": command}), flush=True)
"""


def test_safari_bridge_round_trip_timeout_and_restart():
    bridge = companion_module.SafariBridge(command=[sys.executable, "-c", FAKE_BRIDGE])
    try:
        answer = bridge.request({"op": "list", "text": "Grüße"})
        assert answer["echo"] == {"op": "list", "text": "Grüße"}
        assert bridge.start_count == 1

        hung = bridge.request({"op": "hang"}, timeout=0.5)
        assert hung["ok"] is False and hung["kind"] == "bridge_failed"
        assert bridge.process is None

        again = bridge.request({"op": "list"})
        assert again["ok"] is True
        assert bridge.start_count == 2
    finally:
        bridge.close()


def test_safari_bridge_reports_crashed_process():
    bridge = companion_module.SafariBridge(command=[sys.executable, "-c", "import sys; sys.exit(0)"])
    try:
        answer = bridge.request({"op": "list"}, timeout=2)
        assert answer["ok"] is False
    finally:
        bridge.close()


def test_jxa_bridge_script_is_valid_javascript_syntax():
    node = subprocess.run(["which", "node"], capture_output=True, text=True)
    if node.returncode != 0:
        pytest.skip("node not installed")
    result = subprocess.run(
        ["node", "--check", str(SAFARI_DIR / "safari_bridge.jxa.js")], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


# --- CLI ------------------------------------------------------------------------


def test_check_without_safari_passes(capsys):
    assert companion_module.run_check(check_safari=False) == 0
    output = capsys.readouterr().out
    assert "en -> ml-v9" in output and "de -> ml-de-v8" in output


def test_check_reports_permission_problem():
    class DeniedBridge:
        def request(self, command, timeout=20.0):
            return {"ok": False, "error": "not authorized", "number": -1743}

        def close(self):
            pass

    assert companion_module.run_check(check_safari=True, bridge_factory=DeniedBridge) == 1


def test_check_with_stock_macos_python_3_9():
    stock_python = Path("/usr/bin/python3")
    if not stock_python.exists():
        pytest.skip("/usr/bin/python3 not available")
    probe = subprocess.run([str(stock_python), "-c", "print(1)"], capture_output=True, text=True, timeout=60)
    if probe.returncode != 0:
        pytest.skip("/usr/bin/python3 is only a Command Line Tools stub")
    result = subprocess.run(
        [str(stock_python), str(SAFARI_DIR / "sponsor_skip_safari.py"), "--check", "--no-safari"],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_single_instance_lock(tmp_path):
    first = companion_module.acquire_single_instance_lock(tmp_path)
    assert first is not None
    try:
        # flock locks are per open file, so a second open in the same process conflicts too.
        assert companion_module.acquire_single_instance_lock(tmp_path) is None
    finally:
        first.close()
    second = companion_module.acquire_single_instance_lock(tmp_path)
    assert second is not None
    second.close()


def test_logging_writes_to_log_dir(tmp_path):
    log_path = companion_module.setup_logging(tmp_path / "logs", also_console=False)
    companion_module.logger.info("hello log")
    for handler in companion_module.logger.handlers:
        handler.flush()
    assert log_path == tmp_path / "logs" / "safari.log"
    assert "hello log" in log_path.read_text(encoding="utf-8")
    for handler in list(companion_module.logger.handlers):
        handler.close()
        companion_module.logger.removeHandler(handler)


# --- review fixes ----------------------------------------------------------------


def test_tab_closed_mid_round_does_not_stall_other_tabs(tmp_path):
    companion, bridge, _clock = make_companion(tmp_path)
    bridge.windows = [{"id": 1, "urls": [WATCH_URL_1, WATCH_URL_2]}]
    bridge.page_answers[WATCH_URL_1] = [{"ok": False, "error": "Can't get tab 1", "number": -1728}]
    bridge.page_answers[WATCH_URL_2] = ["NEEDS_INJECT", "IDLE"]
    assert companion.tick() == companion_module.INTERVAL_HOT
    assert len(bridge.injections()) == 1
    assert (1, 1) not in companion.tabs


def test_safari_quitting_during_inject_is_not_counted(tmp_path):
    class QuittingBridge(FakeBridge):
        def request(self, command, timeout=20.0):
            if command["op"] == "js" and command["code"] == "BUNDLE":
                self.calls.append(command)
                return {"ok": True, "running": False}
            return FakeBridge.request(self, command, timeout)

    companion, bridge, _clock = make_companion(tmp_path, QuittingBridge())
    bridge.windows = [{"id": 1, "urls": [WATCH_URL_1]}]
    bridge.page_answers[WATCH_URL_1] = ["NEEDS_INJECT"]
    assert companion.tick() == companion_module.INTERVAL_SAFARI_CLOSED
    assert companion.stats["injected"] == 0


def test_page_data_is_validated(tmp_path):
    bad_requests = [
        {"requestId": 1, "type": "detectSegmentsFromTranscript", "videoId": "../../etc", "language": "en",
         "snippets": ENGLISH},
        {"requestId": 2, "type": "detectSegmentsFromTranscript", "videoId": "Wtg_dseSNeU", "language": "en",
         "snippets": "not a list"},
        {"requestId": 3, "type": "detectSegmentsFromTranscript", "videoId": "Wtg_dseSNeU", "language": "en",
         "snippets": [{"text": "x", "start": 0, "duration": 1}] * (companion_module.MAX_SNIPPETS + 1)},
    ]
    deliveries = companion_module.handle_tab_requests(bad_requests, db_path=tmp_path / "c.sqlite3")
    for delivery in deliveries:
        assert delivery["response"]["ok"] is False
    assert companion_module.handle_tab_requests(5) == []
    many = [{"requestId": i, "type": "nope"} for i in range(100)]
    assert len(companion_module.handle_tab_requests(many)) == companion_module.MAX_REQUESTS_PER_POLL


def test_malformed_poll_payload_does_not_crash_round(tmp_path, caplog):
    companion, bridge, _clock = make_companion(tmp_path)
    bridge.windows = [{"id": 1, "urls": [WATCH_URL_1]}]
    forged = {"requests": 5, "events": [{"videoId": "x\nFAKE LOG LINE", "status": "ready\nFAKE"}]}
    bridge.page_answers[WATCH_URL_1] = [json.dumps(forged)]
    caplog.set_level(logging.INFO, logger="sponsor_skip_safari")
    companion_module.logger.propagate = True
    try:
        assert companion.tick() == companion_module.INTERVAL_HOT
    finally:
        companion_module.logger.propagate = False
    assert "FAKE" not in caplog.text


def test_stop_request_ends_round_and_bridge_wait_early(tmp_path):
    stop = {"value": False}
    companion, bridge, _clock = make_companion(tmp_path)
    companion.should_stop = lambda: stop["value"]
    bridge.windows = [{"id": 1, "urls": [WATCH_URL_1, WATCH_URL_2]}]
    stop["value"] = True
    companion.tick()
    assert bridge.js_calls() == []

    import time as time_module
    hanging = companion_module.SafariBridge(
        command=[sys.executable, "-c", FAKE_BRIDGE], should_stop=lambda: stop["value"]
    )
    try:
        started = time_module.monotonic()
        answer = hanging.request({"op": "hang"}, timeout=10)
        assert answer["ok"] is False
        assert time_module.monotonic() - started < 3
    finally:
        hanging.close()


def test_log_never_contains_full_urls_or_search_queries():
    describe = companion_module.describe_url_for_log
    assert describe("https://www.youtube.com/watch?v=Wtg_dseSNeU&t=26s&list=PLsecret") == "video Wtg_dseSNeU"
    assert describe("https://www.youtube.com/results?search_query=private+thing") == "page /results"
    assert describe("https://www.youtube.com/") == "page /"
    assert describe("https://www.youtube.com/@channel/videos#x") == "page /@channel/videos"
