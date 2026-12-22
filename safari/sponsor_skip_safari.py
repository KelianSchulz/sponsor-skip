#!/usr/bin/env python3
"""Sponsor Skip for macOS Safari - a background program instead of a browser extension.

How it works (details in docs/SAFARI.md):
1. One long-running `osascript -l JavaScript safari_bridge.jxa.js` process talks to
   Safari via Apple Events. We send it JSON lines on stdin.
2. Every few seconds we ask it for the URLs of all Safari tabs (one cheap Apple Event).
3. YouTube tabs that are new or whose URL changed get a short JS check. If our bundle is
   missing on that page, we inject it once (bridge_shim.js + the UNMODIFIED extension
   files content.js, transcript.js, page_bridge.js, content.css).
4. The injected content.js fetches captions inside the page (same origin) and queues a
   detection request. We pick it up, run backend/json_store_detector.py (the same JSON
   models as the Chrome extension, parity-tested against detector.js) and deliver the
   segments back. content.js then shows the usual "Skip sponsor" button.

This file never contacts YouTube itself: all YouTube requests happen inside the page,
so the program cannot get the user's IP address blocked (HTTP 429).
Standard library only, so the installer's venv needs no pip packages.
"""

# Lets us write "str | None" in type hints on Python 3.9 (macOS /usr/bin/python3).
from __future__ import annotations

import argparse
import base64
import fcntl
import json
import logging
import logging.handlers
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import threading
import time

SAFARI_DIR = Path(__file__).resolve().parent
ROOT_DIR = SAFARI_DIR.parent
BACKEND_DIR = ROOT_DIR / "backend"
EXTENSION_DIR = ROOT_DIR / "extension"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import cache  # noqa: E402
import json_store_detector  # noqa: E402

BRIDGE_SCRIPT_PATH = SAFARI_DIR / "safari_bridge.jxa.js"
SHIM_PATH = SAFARI_DIR / "bridge_shim.js"
OSASCRIPT_PATH = "/usr/bin/osascript"

DEFAULT_DATA_DIR = Path.home() / "Library" / "Application Support" / "sponsor-skip-safari"
DEFAULT_LOG_DIR = Path.home() / "Library" / "Logs" / "sponsor-skip"
LOG_FILE_NAME = "safari.log"

MARKER_CSS_JSON = "/*__SAFARI_SHIM_CSS_JSON__*/"
MARKER_TRANSCRIPT_JS = "/*__SAFARI_SHIM_TRANSCRIPT_JS__*/"
MARKER_PAGE_BRIDGE_JS = "/*__SAFARI_SHIM_PAGE_BRIDGE_JS__*/"
MARKER_CONTENT_JS = "/*__SAFARI_SHIM_CONTENT_JS__*/"

# Polling budget (seconds). Idle cost per tick is ~10 ms CPU in osascript, so
# 3 s between ticks keeps the whole program well under 1 % CPU.
INTERVAL_SAFARI_CLOSED = 5.0
INTERVAL_IDLE = 3.0
INTERVAL_HOT = 1.0
INTERVAL_ERROR = 10.0
# How long a tab is polled every second after its URL changed or it sent a request.
HOT_SECONDS = 45.0
# A slow sweep over all YouTube tabs catches reloads, which keep the same URL.
SWEEP_SECONDS = 15.0
PERMISSION_LOG_THROTTLE_SECONDS = 60.0
BRIDGE_TIMEOUT_SECONDS = 20.0
LOCK_RETRY_SECONDS = 30.0

# Limits for data coming from the page. The injected object lives in the page's
# own JavaScript world, so other scripts on youtube.com could send us anything.
MAX_REQUESTS_PER_POLL = 20
MAX_EVENTS_PER_POLL = 25
MAX_SNIPPETS = 20000
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
# Apple Event errors "object does not exist" / "invalid index": the tab was closed.
TAB_GONE_ERROR_NUMBERS = (-1728, -1719)

# Statuses content.js reports when it is done with a video; after one of these
# a tab needs no more fast polling until its URL changes again.
FINAL_STATUSES = ("ready", "no_captions", "error", "livestream", "shorts", "de_unsupported")

# Runs inside each YouTube tab. Answers whether our bundle is present and, if so,
# hands over queued requests/status events (or "IDLE").
POLL_JS = (
    "(function(){var a=window.__SPONSOR_SKIP_SAFARI__;"
    'if(!a){return document.readyState==="loading"?"LOADING":"NEEDS_INJECT";}'
    "return a.poll();})()"
)

logger = logging.getLogger("sponsor_skip_safari")


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------


def build_safari_bundle(root_dir: Path = ROOT_DIR) -> str:
    """Assemble the injected JavaScript from bridge_shim.js and the unmodified extension files."""
    root = Path(root_dir)
    template = (root / "safari" / "bridge_shim.js").read_text(encoding="utf-8")
    css_text = (root / "extension" / "content.css").read_text(encoding="utf-8")
    transcript_js = (root / "extension" / "transcript.js").read_text(encoding="utf-8")
    page_bridge_js = (root / "extension" / "page_bridge.js").read_text(encoding="utf-8")
    content_js = (root / "extension" / "content.js").read_text(encoding="utf-8")

    replacements = [
        (MARKER_CSS_JSON, json.dumps(css_text)),
        (MARKER_TRANSCRIPT_JS, transcript_js),
        (MARKER_PAGE_BRIDGE_JS, page_bridge_js),
        (MARKER_CONTENT_JS, content_js),
    ]
    for marker, _value in replacements:
        if marker not in template:
            raise ValueError("Missing Safari shim placeholder marker: " + marker)

    # str.replace (not re.sub) so backslashes inside the JS stay untouched.
    assembled = template
    for marker, value in replacements:
        assembled = assembled.replace(marker, value, 1)
    return assembled


WATCH_VIDEO_ID_PATTERN = re.compile(r"[?&]v=([A-Za-z0-9_-]{11})")


def describe_url_for_log(url: str) -> str:
    """Short, privacy-friendly description of a tab URL for the log file.

    Full URLs can contain search queries (/results?search_query=...) or playlist
    ids, so we only log the video id of watch pages and the bare path otherwise.
    """
    match = WATCH_VIDEO_ID_PATTERN.search(url)
    if url.startswith("https://www.youtube.com/watch") and match is not None:
        return "video " + match.group(1)
    path = url[len("https://www.youtube.com"):] if url.startswith("https://www.youtube.com") else ""
    path = path.split("?", 1)[0].split("#", 1)[0]
    return "page " + (path[:60] or "/")


def is_youtube_url(url: object) -> bool:
    # Same match pattern as the Chrome manifest ("https://www.youtube.com/*").
    return isinstance(url, str) and url.startswith("https://www.youtube.com/")


# ---------------------------------------------------------------------------
# Safari bridge process
# ---------------------------------------------------------------------------


class SafariBridge:
    """Owns the long-running osascript process and does one request/answer at a time."""

    def __init__(
        self,
        script_path: Path = BRIDGE_SCRIPT_PATH,
        command: list[str] | None = None,
        should_stop=None,
    ):
        # should_stop: optional function; when it returns True we stop waiting
        # for an answer, so SIGTERM does not have to wait for a 20 s timeout.
        self.should_stop = should_stop
        if command is None:
            command = [OSASCRIPT_PATH, "-l", "JavaScript", str(script_path)]
        self.command = command
        self.process: subprocess.Popen | None = None
        self.read_buffer = b""
        self.start_count = 0

    def _start(self) -> None:
        # stderr is inherited, so osascript errors land in launchd.log.
        self.process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.read_buffer = b""
        self.start_count += 1

    def close(self) -> None:
        process = self.process
        self.process = None
        if process is None:
            return
        try:
            # Closing stdin makes the bridge's read loop see EOF and exit cleanly.
            if process.stdin is not None:
                process.stdin.close()
            # 1 s is plenty for a clean exit and stays well inside launchd's 20 s stop timeout.
            process.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
            process.wait()

    def _read_line(self, timeout: float) -> bytes | None:
        deadline = time.monotonic() + timeout
        while b"\n" not in self.read_buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            if self.should_stop is not None and self.should_stop():
                return None
            # select() waits until the pipe has data, without busy-looping. We wake up
            # at least every 0.5 s to notice a stop request.
            ready, _unused_w, _unused_x = select.select([self.process.stdout], [], [], min(remaining, 0.5))
            if not ready:
                continue
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if chunk == b"":
                return None
            self.read_buffer += chunk
        line, _newline, rest = self.read_buffer.partition(b"\n")
        self.read_buffer = rest
        return line

    def request(self, command: dict, timeout: float = BRIDGE_TIMEOUT_SECONDS) -> dict:
        if self.process is None or self.process.poll() is not None:
            self._start()
        try:
            self.process.stdin.write(json.dumps(command).encode("utf-8") + b"\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            self.close()
            return {"ok": False, "kind": "bridge_failed", "error": "bridge write failed: " + str(error)}

        line = self._read_line(timeout)
        if line is None:
            # Hung or crashed: restart on the next request instead of waiting forever.
            self.close()
            return {"ok": False, "kind": "bridge_failed", "error": "bridge did not answer"}
        try:
            answer = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {"ok": False, "kind": "bridge_failed", "error": "bridge sent invalid JSON"}
        if not isinstance(answer, dict):
            return {"ok": False, "kind": "bridge_failed", "error": "bridge sent non-object JSON"}
        return answer


def classify_bridge_error(answer: dict) -> str:
    """Return 'apple_events_js_disabled', 'automation_denied' or 'other'."""
    text = str(answer.get("error") or "").lower()
    if "allow javascript from apple events" in text or "javascript von apple-events erlauben" in text:
        return "apple_events_js_disabled"
    if (
        answer.get("number") == -1743
        or "-1743" in text
        or "not authorized to send apple events" in text
        or "keine berechtigung zum senden von apple-events" in text
    ):
        return "automation_denied"
    return "other"


def format_permission_help(error_kind: str) -> str:
    """Short German + English instructions for the two permission problems."""
    if error_kind == "apple_events_js_disabled":
        return (
            "Safari blocked JavaScript from Apple Events.\n"
            "  DE: Safari -> Einstellungen -> Erweitert -> 'Funktionen fuer Web-Entwickler anzeigen',\n"
            "      dann Menue Entwickler -> 'JavaScript von Apple-Events erlauben'.\n"
            "  EN: Safari -> Settings -> Advanced -> 'Show features for web developers',\n"
            "      then menu Develop -> 'Allow JavaScript from Apple Events'."
        )
    if error_kind == "automation_denied":
        return (
            "macOS denied permission to control Safari (error -1743).\n"
            "  DE: Systemeinstellungen -> Datenschutz & Sicherheit -> Automation -> Safari erlauben.\n"
            "  EN: System Settings -> Privacy & Security -> Automation -> allow Safari."
        )
    return "Communication with Safari failed. Run with --check for diagnostics."


# ---------------------------------------------------------------------------
# Detection requests from the page
# ---------------------------------------------------------------------------


def is_valid_video_id(video_id: object) -> bool:
    return isinstance(video_id, str) and VIDEO_ID_PATTERN.match(video_id) is not None


def _handle_detect_from_transcript(request: dict, use_cache: bool, db_path: Path | None) -> dict:
    video_id = request.get("videoId")
    if not is_valid_video_id(video_id):
        return {"ok": False, "error": "Invalid video id"}
    language = str(request.get("language") or "")[:20]
    snippets = request.get("snippets")
    if not isinstance(snippets, list) or len(snippets) > MAX_SNIPPETS:
        return {"ok": False, "error": "Invalid snippets"}
    chapters = request.get("chapters")
    if not isinstance(chapters, list):
        chapters = []
    video_duration = request.get("videoDuration")
    if not isinstance(video_duration, (int, float)) or isinstance(video_duration, bool):
        video_duration = None

    method = json_store_detector.choose_method_name(language)
    if use_cache and video_id:
        cached_segments = cache.get_cached_segments(video_id, method, db_path=db_path)
        if cached_segments is not None:
            return {"ok": True, "segments": cached_segments, "method": method, "cached": True}

    detection = json_store_detector.detect_with_method(
        snippets,
        language,
        chapters=chapters,
        video_duration=video_duration,
    )
    if use_cache and video_id:
        cache.save_segments(video_id, detection["method"], detection["segments"], db_path=db_path)
        base_language = language.split("-")[0].lower() if language else ""
        if base_language:
            cache.save_language(video_id, base_language, db_path=db_path)
    return {"ok": True, "segments": detection["segments"], "method": detection["method"], "cached": False}


def _handle_get_segments(request: dict, use_cache: bool, db_path: Path | None) -> dict:
    # content.js asks for this only when the in-page transcript failed. The Chrome
    # store build answers from its cache only; we do the same and never fetch
    # anything from YouTube in Python.
    video_id = request.get("videoId")
    if use_cache and is_valid_video_id(video_id):
        cached_language = cache.get_cached_language(video_id, db_path=db_path)
        if cached_language:
            method = json_store_detector.choose_method_name(cached_language)
            cached_segments = cache.get_cached_segments(video_id, method, db_path=db_path)
            if cached_segments is not None:
                return {"ok": True, "segments": cached_segments, "method": method, "cached": True}
    return {"ok": False, "error": "Captions unavailable"}


def handle_tab_requests(requests: list, use_cache: bool = True, db_path: Path | None = None) -> list[dict]:
    """Answer every queued page request; returns the list delivered back to the page."""
    deliveries = []
    if not isinstance(requests, list):
        return deliveries
    for request in requests[:MAX_REQUESTS_PER_POLL]:
        if not isinstance(request, dict):
            continue
        request_type = request.get("type")
        try:
            if request_type == "detectSegmentsFromTranscript":
                response = _handle_detect_from_transcript(request, use_cache, db_path)
            elif request_type == "getSegments":
                response = _handle_get_segments(request, use_cache, db_path)
            else:
                response = {"ok": False, "error": "Unsupported request type: " + str(request_type or "")}
        except Exception as error:  # one broken request must not stop the daemon
            logger.exception("Request %s failed", request_type)
            response = {"ok": False, "error": str(error)}
        deliveries.append(
            {
                "requestId": request.get("requestId"),
                "cacheKey": request.get("cacheKey"),
                "response": response,
            }
        )
    return deliveries


def encode_delivery_js(deliveries: list[dict]) -> str:
    """JS call that hands the answers to the page. Base64 avoids any quoting problems."""
    payload_bytes = json.dumps({"deliveries": deliveries}, ensure_ascii=False).encode("utf-8")
    encoded = base64.b64encode(payload_bytes).decode("ascii")
    return 'window.__SPONSOR_SKIP_SAFARI__ && window.__SPONSOR_SKIP_SAFARI__.deliver("' + encoded + '")'


# ---------------------------------------------------------------------------
# Polling loop
# ---------------------------------------------------------------------------


class TabState:
    def __init__(self, url: str, hot_until: float):
        self.url = url
        self.hot_until = hot_until


class Companion:
    """Decides which tabs to look at and when; one call to tick() = one polling round."""

    def __init__(
        self,
        bridge,
        bundle_js: str,
        use_cache: bool = True,
        db_path: Path | None = None,
        clock=time.monotonic,
        should_stop=None,
    ):
        self.bridge = bridge
        self.should_stop = should_stop
        self.bundle_js = bundle_js
        self.use_cache = use_cache
        self.db_path = db_path
        self.clock = clock
        # Key: (window id, 1-based tab index) as reported by Safari.
        self.tabs: dict[tuple[int, int], TabState] = {}
        self.next_sweep = 0.0
        self.last_permission_kind: str | None = None
        self.last_permission_log = 0.0
        self.stats = {"injected": 0, "delivered": 0, "polls": 0}

    def _report_error(self, answer: dict) -> float:
        kind = classify_bridge_error(answer)
        now = self.clock()
        if kind in ("apple_events_js_disabled", "automation_denied"):
            # Log a permission problem once a minute, not every 10 s.
            if kind != self.last_permission_kind or now - self.last_permission_log >= PERMISSION_LOG_THROTTLE_SECONDS:
                logger.warning(format_permission_help(kind))
                self.last_permission_kind = kind
                self.last_permission_log = now
        else:
            logger.warning("Safari bridge error: %s", answer.get("error"))
        return INTERVAL_ERROR

    def tick(self) -> float:
        """Run one round and return how many seconds to wait before the next one."""
        answer = self.bridge.request({"op": "list"})
        if not answer.get("ok"):
            return self._report_error(answer)
        if not answer.get("running"):
            self.tabs.clear()
            return INTERVAL_SAFARI_CLOSED
        self.last_permission_kind = None

        now = self.clock()
        youtube_tabs: dict[tuple[int, int], str] = {}
        for window in answer.get("windows") or []:
            urls = window.get("urls") or []
            for position, url in enumerate(urls, start=1):
                if is_youtube_url(url):
                    youtube_tabs[(window.get("id"), position)] = url

        # Forget tabs that were closed; a new or changed URL makes a tab "hot".
        for key in list(self.tabs.keys()):
            if key not in youtube_tabs:
                del self.tabs[key]
        for key, url in youtube_tabs.items():
            known = self.tabs.get(key)
            if known is None or known.url != url:
                self.tabs[key] = TabState(url, now + HOT_SECONDS)

        sweep_due = now >= self.next_sweep
        if sweep_due:
            self.next_sweep = now + SWEEP_SECONDS
        for key, tab in list(self.tabs.items()):
            if self.should_stop is not None and self.should_stop():
                return INTERVAL_IDLE
            if sweep_due or tab.hot_until > now:
                error_interval = self._poll_tab(key, tab)
                if error_interval is not None:
                    return error_interval

        if not self.tabs:
            return INTERVAL_IDLE
        for tab in self.tabs.values():
            if tab.hot_until > self.clock():
                return INTERVAL_HOT
        return INTERVAL_IDLE

    @staticmethod
    def _tab_gone(answer: dict) -> bool:
        return answer.get("kind") == "tab_changed" or answer.get("number") in TAB_GONE_ERROR_NUMBERS

    def _run_js(self, key: tuple[int, int], tab: TabState, code: str) -> dict:
        return self.bridge.request({"op": "js", "window": key[0], "tab": key[1], "url": tab.url, "code": code})

    def _poll_tab(self, key: tuple[int, int], tab: TabState) -> float | None:
        """Look at one tab. Returns an interval only when we must stop this round."""
        self.stats["polls"] += 1
        answer = self._run_js(key, tab, POLL_JS)
        if not answer.get("ok"):
            if self._tab_gone(answer):
                # Tabs moved; the next list call sees the new layout.
                del self.tabs[key]
                return None
            return self._report_error(answer)
        if not answer.get("running", True):
            return INTERVAL_SAFARI_CLOSED

        result = answer.get("result")
        now = self.clock()
        if result == "NEEDS_INJECT":
            inject_answer = self._run_js(key, tab, self.bundle_js)
            if not inject_answer.get("ok"):
                if self._tab_gone(inject_answer):
                    del self.tabs[key]
                    return None
                return self._report_error(inject_answer)
            if not inject_answer.get("running", True):
                return INTERVAL_SAFARI_CLOSED
            self.stats["injected"] += 1
            logger.info(
                "Injected into tab %s:%s (%s): %s",
                key[0], key[1], describe_url_for_log(tab.url), inject_answer.get("result"),
            )
            tab.hot_until = now + HOT_SECONDS
            return None
        if result == "LOADING":
            tab.hot_until = max(tab.hot_until, now + INTERVAL_HOT * 5)
            return None
        if result in (None, "IDLE") or not isinstance(result, str):
            return None

        try:
            payload = json.loads(result)
        except json.JSONDecodeError:
            logger.warning("Unexpected poll answer from tab %s:%s: %.200s", key[0], key[1], result)
            return None
        if not isinstance(payload, dict):
            return None

        requests = payload.get("requests")
        events = payload.get("events")
        if not isinstance(requests, list):
            requests = []
        if not isinstance(events, list):
            events = []
        finished = False
        for event in events[:MAX_EVENTS_PER_POLL]:
            if not isinstance(event, dict):
                continue
            status = event.get("status")
            segments = event.get("segments") if isinstance(event.get("segments"), list) else []
            # Only log values we validated, so page data cannot forge log lines.
            video_id = event.get("videoId") if is_valid_video_id(event.get("videoId")) else "-"
            status_text = status if status in FINAL_STATUSES or status == "loading" else "other"
            logger.info(
                "Tab %s:%s video %s: %s (segments=%s)",
                key[0], key[1], video_id, status_text, json.dumps(segments[:20])[:1000],
            )
            finished = status in FINAL_STATUSES

        if requests:
            deliveries = handle_tab_requests(requests, use_cache=self.use_cache, db_path=self.db_path)
            deliver_answer = self._run_js(key, tab, encode_delivery_js(deliveries))
            if not deliver_answer.get("ok"):
                if self._tab_gone(deliver_answer):
                    del self.tabs[key]
                    return None
                return self._report_error(deliver_answer)
            if not deliver_answer.get("running", True):
                return INTERVAL_SAFARI_CLOSED
            self.stats["delivered"] += len(deliveries)
            for delivery in deliveries:
                response = delivery["response"]
                logger.info(
                    "Delivered to tab %s:%s: ok=%s method=%s segments=%s",
                    key[0], key[1], response.get("ok"), response.get("method"), json.dumps(response.get("segments")),
                )
            # Keep polling quickly until content.js reports the final status.
            tab.hot_until = now + HOT_SECONDS
        elif finished:
            tab.hot_until = 0.0
        return None


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------


def _self_test_snippets(lines: list[tuple[str, float]]) -> list[dict]:
    snippets = []
    for text, start in lines:
        snippets.append({"text": text, "start": start, "duration": 3.8})
    return snippets


EN_SELF_TEST = [
    ("Welcome back to the channel where we build a custom desk.", 0.0),
    ("First we measure the oak boards and cut them to exact length.", 4.0),
    ("Before we sand the tabletop I want to tell you about today's sponsor.", 100.0),
    ("This video is sponsored by NordVPN, the best VPN for staying safe online.", 104.0),
    ("Whether you travel or work from coffee shops NordVPN encrypts your connection.", 108.0),
    ("Go to nordvpn.com/woodwork or click the link in the description below.", 112.0),
    ("Use my promo code WOODWORK to get 70% off a two year plan plus four free months.", 116.0),
    ("Thanks again to NordVPN for sponsoring today's video.", 120.0),
    ("Now let's get back to the build and start sanding.", 126.0),
]

DE_SELF_TEST = [
    ("Hallo und herzlich willkommen zu einem neuen Video auf diesem Kanal.", 0.0),
    ("Heute schauen wir uns die neue Grafikkarte im Benchmark Vergleich an.", 4.0),
    ("Bevor wir zu den Ergebnissen kommen, ein kurzer Hinweis zu unserem Sponsor.", 80.0),
    ("Dieses Video wird gesponsert von NordVPN, unserem heutigen Werbepartner.", 84.0),
    ("Mit NordVPN schuetzt ihr eure Daten im oeffentlichen WLAN per Klick.", 88.0),
    ("Klickt dafuer einfach auf den Link unten in der Videobeschreibung.", 92.0),
    ("Mit meinem Rabattcode TECHDE bekommt ihr 70 Prozent Rabatt und vier Monate gratis.", 96.0),
    ("Vielen Dank an NordVPN fuers Sponsern dieses Videos. Werbung Ende.", 100.0),
    ("Kommen wir jetzt direkt zu den ersten Messwerten im Spieltest.", 108.0),
]


def run_check(check_safari: bool, bridge_factory=SafariBridge) -> int:
    """Print diagnostics; returns the process exit code."""
    print("Sponsor Skip Safari companion check:")
    print(f"  Python {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info < (3, 9):
        print("  [FAIL] Python 3.9 or newer is required.")
        return 1
    if not Path(OSASCRIPT_PATH).exists():
        print(f"  [FAIL] {OSASCRIPT_PATH} not found (macOS required).")
        return 1
    if not BRIDGE_SCRIPT_PATH.exists():
        print(f"  [FAIL] {BRIDGE_SCRIPT_PATH} is missing.")
        return 1
    print("  [OK] osascript and Safari bridge script found")

    try:
        english = json_store_detector.detect_with_method(_self_test_snippets(EN_SELF_TEST), "en", video_duration=600.0)
        german = json_store_detector.detect_with_method(_self_test_snippets(DE_SELF_TEST), "de", video_duration=400.0)
        other = json_store_detector.detect_with_method(_self_test_snippets(EN_SELF_TEST), "fr", video_duration=600.0)
    except Exception as error:
        print(f"  [FAIL] Detector could not run: {error}")
        return 1
    if english["method"] != "ml-v9" or not english["segments"]:
        print(f"  [FAIL] English self-test: {english}")
        return 1
    if german["method"] != "ml-de-v8" or not german["segments"]:
        print(f"  [FAIL] German self-test: {german}")
        return 1
    print(
        f"  [OK] Detector: en -> {english['method']}, de -> {german['method']}, "
        f"other languages -> {other['method']}"
    )

    try:
        bundle_js = build_safari_bundle()
    except (OSError, ValueError) as error:
        print(f"  [FAIL] Could not build the injected bundle: {error}")
        return 1
    print(f"  [OK] Injected bundle built ({len(bundle_js.encode('utf-8')) / 1024.0:.1f} KB)")

    if not check_safari:
        print("  [SKIP] Safari connection not tested (--no-safari)")
        return 0

    bridge = bridge_factory()
    try:
        answer = bridge.request({"op": "list"})
    finally:
        bridge.close()
    if not answer.get("ok"):
        kind = classify_bridge_error(answer)
        print(f"  [FAIL] Safari connection: {answer.get('error')}")
        print(format_permission_help(kind))
        return 1
    if not answer.get("running"):
        print("  [INFO] Safari is not running (it is never started by this program).")
        return 0
    youtube_count = 0
    for window in answer.get("windows") or []:
        for url in window.get("urls") or []:
            if is_youtube_url(url):
                youtube_count += 1
    print(f"  [OK] Safari reachable ({len(answer.get('windows') or [])} window(s), {youtube_count} YouTube tab(s))")
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def setup_logging(log_dir: Path, also_console: bool) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / LOG_FILE_NAME
    # Rotating file: at most 3 x 1 MB, so the log can never fill the disk.
    file_handler = logging.handlers.RotatingFileHandler(log_path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler.setFormatter(formatter)
    logger.handlers.clear()
    logger.addHandler(file_handler)
    if also_console:
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return log_path


def acquire_single_instance_lock(data_dir: Path):
    """Return an open lock file, or None if another companion already runs."""
    data_dir.mkdir(parents=True, exist_ok=True)
    lock_file = open(data_dir / "companion.lock", "w")
    try:
        # flock is released automatically when the process exits, even after a crash.
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_file.close()
        return None
    return lock_file


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sponsor Skip for macOS Safari (background program).")
    parser.add_argument("--check", action="store_true", help="Run diagnostics and exit.")
    parser.add_argument("--no-safari", action="store_true", help="With --check: do not contact Safari.")
    parser.add_argument("--once", action="store_true", help="Run a single polling round and exit.")
    parser.add_argument("--print-bundle", action="store_true", help="Print the injected JavaScript and exit.")
    parser.add_argument("--daemon", action="store_true", help="Log only to the log file (used by launchd).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Folder for cache and lock file.")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR, help="Folder for safari.log.")
    parser.add_argument("--no-cache", action="store_true", help="Do not read or write the SQLite cache.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.print_bundle:
        sys.stdout.write(build_safari_bundle())
        return 0
    if args.check:
        return run_check(check_safari=not args.no_safari)

    log_path = setup_logging(args.log_dir, also_console=not args.daemon)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.data_dir / "cache.sqlite3"
    stop_event = threading.Event()
    bridge = SafariBridge(should_stop=stop_event.is_set)
    companion = Companion(
        bridge, build_safari_bundle(), use_cache=not args.no_cache, db_path=db_path, should_stop=stop_event.is_set
    )

    if args.once:
        try:
            companion.tick()
        finally:
            companion.bridge.close()
        return 0

    def request_stop(_signum, _frame) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    lock_file = acquire_single_instance_lock(args.data_dir)
    if lock_file is None and not args.daemon:
        logger.warning("Another Sponsor Skip Safari companion is already running; exiting.")
        return 0
    if lock_file is None:
        # Under launchd we wait instead of exiting: an exit would leave the agent
        # stopped until the next login after the other copy ends.
        logger.warning("Another companion is running; waiting until it stops.")
        while lock_file is None and not stop_event.wait(LOCK_RETRY_SECONDS):
            lock_file = acquire_single_instance_lock(args.data_dir)
        if lock_file is None:
            return 0

    logger.info("Sponsor Skip Safari companion started (pid %s, log %s, cache %s)", os.getpid(), log_path, db_path)
    try:
        while not stop_event.is_set():
            try:
                wait_seconds = companion.tick()
            except Exception:
                logger.exception("Unexpected error in polling round")
                companion.bridge.close()
                wait_seconds = INTERVAL_ERROR
            # Event.wait sleeps without CPU use and wakes up at once on SIGTERM.
            stop_event.wait(wait_seconds)
    finally:
        companion.bridge.close()
        logger.info("Sponsor Skip Safari companion stopped (%s)", companion.stats)
        lock_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
