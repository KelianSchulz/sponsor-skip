#!/usr/bin/env python3
from __future__ import annotations

"""macOS Safari companion for Sponsor Skip (zero extension, zero third-party deps).

Why: macOS Safari blocks https://www.youtube.com -> http://127.0.0.1 Mixed Content
and resets unsigned Xcode Safari Web Extensions on every restart. Communicating
with open YouTube tabs via AppleEvents (osascript) + pure-stdlib JSON ML inference
avoids local HTTP servers, custom Root CAs, Xcode, and pip/npm installs.
"""

import argparse
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import plistlib
import signal
import subprocess
import sys
import time
from typing import Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import cache  # noqa: E402
import json_store_detector  # noqa: E402

try:
    import transcript  # noqa: E402
except ImportError:
    transcript = None

LAUNCH_AGENT_LABEL = "io.github.kelianschulz.sponsor-skip.safari"
DEFAULT_PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / (LAUNCH_AGENT_LABEL + ".plist")
DEFAULT_LOG_PATH = Path.home() / "Library" / "Logs" / "SponsorSkip-Safari.log"

MARKER_CSS_JSON = "/*__SAFARI_SHIM_CSS_JSON__*/"
MARKER_TRANSCRIPT_JS = "/*__SAFARI_SHIM_TRANSCRIPT_JS__*/"
MARKER_PAGE_BRIDGE_JS = "/*__SAFARI_SHIM_PAGE_BRIDGE_JS__*/"
MARKER_CONTENT_JS = "/*__SAFARI_SHIM_CONTENT_JS__*/"

PERMISSION_LOG_THROTTLE_SECONDS = 60.0

POLL_APPLESCRIPT = r'''
if application "Safari" is not running then
    return "SAFARI_CLOSED"
end if
set pollJs to "(function(){var a=window.__SPONSOR_SKIP_SAFARI__;if(!a){return document.readyState===\"loading\"?\"LOADING\":\"NEEDS_INJECT\";}return a.poll();})()"
set tabDelim to character id 9
set lfDelim to character id 10
set rows to {}
set ytCount to 0

tell application "Safari"
    set winList to every window
    repeat with w in winList
        try
            set winId to id of w
            set tabList to every tab of w
            set tabIdx to 0
            repeat with t in tabList
                set tabIdx to tabIdx + 1
                try
                    set tabUrl to URL of t
                    if tabUrl is not missing value then
                        if tabUrl starts with "https://www.youtube.com/" or tabUrl starts with "https://m.youtube.com/" or tabUrl starts with "http://www.youtube.com/" then
                            set ytCount to ytCount + 1
                            set pollResult to (do JavaScript pollJs in t)
                            if pollResult is not missing value and pollResult is not "IDLE" then
                                set end of rows to ((winId as text) & tabDelim & (tabIdx as text) & tabDelim & tabUrl & tabDelim & (pollResult as text))
                            end if
                        end if
                    end if
                on error errMsg number errNum
                    if errNum is -1743 or errMsg contains "Allow JavaScript from Apple Events" or errMsg contains "JavaScript von Apple-Events erlauben" or errMsg contains "Not authorized to send Apple events" then
                        error errMsg number errNum
                    end if
                end try
            end repeat
        on error errMsg number errNum
            if errNum is -1743 or errMsg contains "Allow JavaScript from Apple Events" or errMsg contains "JavaScript von Apple-Events erlauben" or errMsg contains "Not authorized to send Apple events" then
                error errMsg number errNum
            end if
        end try
    end repeat
end tell

if ytCount is 0 then
    return "NO_YOUTUBE"
end if
if (count of rows) is 0 then
    return "HAS_YOUTUBE_IDLE"
end if

set AppleScript's text item delimiters to lfDelim
set outText to rows as text
set AppleScript's text item delimiters to ""
return outText
'''.strip()

INJECT_APPLESCRIPT = r'''
on run argv
    if application "Safari" is not running then
        return "SAFARI_CLOSED"
    end if
    set winId to (item 1 of argv) as integer
    set tabIdx to (item 2 of argv) as integer
    set bundleJs to item 3 of argv
    tell application "Safari"
        return (do JavaScript bundleJs in tab tabIdx of window id winId)
    end tell
end run
'''.strip()

DELIVER_APPLESCRIPT = r'''
on run argv
    if application "Safari" is not running then
        return "SAFARI_CLOSED"
    end if
    set winId to (item 1 of argv) as integer
    set tabIdx to (item 2 of argv) as integer
    set jsCall to item 3 of argv
    tell application "Safari"
        return (do JavaScript jsCall in tab tabIdx of window id winId)
    end tell
end run
'''.strip()


def build_safari_bundle(root_dir: Path = ROOT_DIR) -> str:
    """Assemble the self-contained Safari injection bundle from the existing extension scripts."""
    root = Path(root_dir)
    shim_path = root / "tools" / "safari_bridge_shim.js"
    css_path = root / "extension" / "content.css"
    transcript_path = root / "extension" / "transcript.js"
    page_bridge_path = root / "extension" / "page_bridge.js"
    content_path = root / "extension" / "content.js"

    template = shim_path.read_text(encoding="utf-8")
    css_text = css_path.read_text(encoding="utf-8")
    transcript_js = transcript_path.read_text(encoding="utf-8")
    page_bridge_js = page_bridge_path.read_text(encoding="utf-8")
    content_js = content_path.read_text(encoding="utf-8")

    replacements = [
        (MARKER_CSS_JSON, json.dumps(css_text)),
        (MARKER_TRANSCRIPT_JS, transcript_js),
        (MARKER_PAGE_BRIDGE_JS, page_bridge_js),
        (MARKER_CONTENT_JS, content_js),
    ]
    for marker, _ in replacements:
        if marker not in template:
            raise ValueError("Missing Safari shim placeholder marker: " + marker)

    # Use str.replace (never re.sub) so backslashes inside JS regex literals stay untouched.
    assembled = template
    for marker, value in replacements:
        assembled = assembled.replace(marker, value, 1)
    return assembled


def is_safari_running() -> bool:
    """Return True if Safari is currently running, without ever launching it."""
    try:
        proc = subprocess.run(
            ["/usr/bin/pgrep", "-x", "Safari"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return False
    return proc.returncode == 0


def run_osascript(
    script: str,
    args: list[str] | None = None,
    timeout: float = 10.0,
) -> subprocess.CompletedProcess:
    """Run an AppleScript passed on stdin via /usr/bin/osascript."""
    cmd = ["/usr/bin/osascript", "-"]
    if args:
        cmd.extend(args)
    return subprocess.run(
        cmd,
        input=script,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def parse_poll_output(stdout: str) -> tuple[str, list[dict]]:
    """Parse POLL_APPLESCRIPT output into ('safari_closed'|'no_youtube'|'idle'|'active', rows)."""
    raw_text = stdout or ""
    trimmed = raw_text.strip()
    if not trimmed or trimmed == "NO_YOUTUBE":
        return ("no_youtube", [])
    if trimmed == "SAFARI_CLOSED":
        return ("safari_closed", [])
    if trimmed == "HAS_YOUTUBE_IDLE":
        return ("idle", [])

    # Split strictly on LF (character id 10 in POLL_APPLESCRIPT), stripping only CR/LF.
    # str.splitlines() would break JSON payloads containing U+2028, U+2029, or U+0085.
    rows: list[dict] = []
    for raw_line in raw_text.strip("\r\n").split("\n"):
        line = raw_line.strip("\r")
        if not line:
            continue
        parts = line.split("\t", 3)
        if len(parts) != 4:
            continue
        try:
            window_id = int(parts[0])
            tab_index = int(parts[1])
        except ValueError:
            continue
        url = parts[2]
        result = parts[3]
        if result == "IDLE":
            continue
        rows.append(
            {
                "window_id": window_id,
                "tab_index": tab_index,
                "url": url,
                "result": result,
            }
        )

    if not rows:
        return ("idle", [])
    return ("active", rows)


def classify_osascript_error(stderr: str) -> str:
    """Classify osascript stderr into permission error categories or 'other'."""
    lower = (stderr or "").lower()
    if (
        "allow javascript from apple events" in lower
        or "javascript von apple-events erlauben" in lower
    ):
        return "apple_events_js_disabled"
    if (
        "-1743" in lower
        or "not authorized to send apple events" in lower
        or "keine berechtigung zum senden von apple-events" in lower
    ):
        return "automation_denied"
    return "other"


def format_permission_help(error_kind: str) -> str:
    """Return concise German + English remediation instructions for Safari IPC errors."""
    if error_kind == "apple_events_js_disabled":
        return (
            "Safari blocked 'do JavaScript' from Apple Events.\n"
            "  DE: Safari -> Einstellungen (Cmd+,) -> Erweitert -> 'Funktionen fuer Web-Entwickler anzeigen',\n"
            "      dann Menueleiste Entwickler -> 'JavaScript von Apple-Events erlauben' aktivieren.\n"
            "  EN: Safari -> Settings (Cmd+,) -> Advanced -> 'Show features for web developers',\n"
            "      then menu bar Develop -> 'Allow JavaScript from Apple Events'."
        )
    if error_kind == "automation_denied":
        return (
            "macOS denied Automation permission to control Safari (error -1743).\n"
            "  DE: Systemeinstellungen -> Datenschutz & Sicherheit -> Automation ->\n"
            "      Terminal / Python erlauben, Safari zu steuern (Reset bei Bedarf: tccutil reset AppleEvents).\n"
            "  EN: System Settings -> Privacy & Security -> Automation ->\n"
            "      enable Safari for your Terminal / Python app (if needed: tccutil reset AppleEvents)."
        )
    return "osascript failed while communicating with Safari. Run with --check for diagnostics."


def _handle_detect_from_transcript(
    req: dict,
    use_cache: bool,
    db_path: Path | None,
) -> dict:
    video_id = str(req.get("videoId") or "")
    language = str(req.get("language") or "")
    snippets = req.get("snippets") or []
    chapters = req.get("chapters") or []
    video_duration = req.get("videoDuration")

    method = json_store_detector.choose_method_name(language)
    if use_cache and video_id:
        cached_segments = cache.get_cached_segments(video_id, method, db_path=db_path)
        if cached_segments is not None:
            return {
                "ok": True,
                "segments": cached_segments,
                "method": method,
                "cached": True,
            }

    detection = json_store_detector.detect_with_method(
        snippets,
        language,
        chapters=chapters,
        video_duration=video_duration,
    )
    detected_method = detection["method"]
    detected_segments = detection["segments"]

    if use_cache and video_id:
        cache.save_segments(video_id, detected_method, detected_segments, db_path=db_path)
        base_lang = language.split("-")[0].lower() if language else ""
        if base_lang:
            cache.save_language(video_id, base_lang, db_path=db_path)

    return {
        "ok": True,
        "segments": detected_segments,
        "method": detected_method,
        "cached": False,
    }


def _handle_get_segments(
    req: dict,
    use_cache: bool,
    db_path: Path | None,
) -> dict:
    video_id = str(req.get("videoId") or "")
    if use_cache and video_id:
        cached_language = cache.get_cached_language(video_id, db_path=db_path)
        if cached_language:
            method = json_store_detector.choose_method_name(cached_language)
            cached_segments = cache.get_cached_segments(video_id, method, db_path=db_path)
            if cached_segments is not None:
                return {
                    "ok": True,
                    "segments": cached_segments,
                    "method": method,
                    "cached": True,
                }

    if transcript is not None and video_id:
        try:
            fetched = transcript.fetch_transcript(video_id)
            detection = json_store_detector.detect_with_method(
                fetched["snippets"],
                fetched["language"],
            )
            if use_cache:
                cache.save_segments(
                    video_id,
                    detection["method"],
                    detection["segments"],
                    db_path=db_path,
                )
                cache.save_language(video_id, fetched["language"], db_path=db_path)
            return {
                "ok": True,
                "segments": detection["segments"],
                "method": detection["method"],
                "cached": False,
            }
        except Exception:
            pass

    return {"ok": False, "error": "Captions unavailable"}


def handle_tab_requests(
    requests: list[dict],
    use_cache: bool = True,
    db_path: Path | None = None,
) -> list[dict]:
    """Process bridge requests from a Safari tab and return delivery payloads."""
    deliveries: list[dict] = []
    for req in requests:
        if not isinstance(req, dict):
            continue
        request_id = req.get("requestId")
        cache_key = req.get("cacheKey")
        req_type = req.get("type")

        if req_type == "detectSegmentsFromTranscript":
            response = _handle_detect_from_transcript(req, use_cache=use_cache, db_path=db_path)
        elif req_type == "getSegments":
            response = _handle_get_segments(req, use_cache=use_cache, db_path=db_path)
        else:
            response = {"ok": False, "error": "Unsupported request type: " + str(req_type or "")}

        deliveries.append(
            {
                "requestId": request_id,
                "cacheKey": cache_key,
                "response": response,
            }
        )
    return deliveries


def encode_delivery_js(deliveries: list[dict]) -> str:
    """Encode deliveries as a UTF-8 base64 call to window.__SPONSOR_SKIP_SAFARI__.deliver."""
    payload_bytes = json.dumps({"deliveries": deliveries}, ensure_ascii=False).encode("utf-8")
    encoded = base64.b64encode(payload_bytes).decode("ascii")
    return 'window.__SPONSOR_SKIP_SAFARI__ && window.__SPONSOR_SKIP_SAFARI__.deliver("' + encoded + '")'


def _format_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def _log_status_events(events: list[dict], log_fn: Callable[[str], None] | None) -> None:
    if log_fn is None:
        return
    for event in events:
        if not isinstance(event, dict):
            continue
        video_id = event.get("videoId") or "-"
        status = event.get("status") or "unknown"
        method = event.get("method")
        segments = event.get("segments")
        seg_count = len(segments) if isinstance(segments, list) else 0
        if status == "ready":
            method_text = str(method or "unknown")
            log_fn(f"[{_format_timestamp()}] {video_id}: ready ({method_text}, {seg_count} segment(s))")
        elif status in ("no_captions", "livestream", "shorts", "error"):
            log_fn(f"[{_format_timestamp()}] {video_id}: {status}")


def run_cycle(
    bundle_js: str,
    use_cache: bool = True,
    db_path: Path | None = None,
    log_fn: Callable[[str], None] | None = print,
) -> dict:
    """Run one discovery, injection, and detection cycle across Safari YouTube tabs."""
    if not is_safari_running():
        return {
            "state": "safari_closed",
            "injected": 0,
            "delivered": 0,
            "error_kind": None,
            "stderr": "",
        }

    try:
        poll_proc = run_osascript(POLL_APPLESCRIPT)
    except subprocess.TimeoutExpired as error:
        return {
            "state": "error",
            "injected": 0,
            "delivered": 0,
            "error_kind": "other",
            "stderr": "osascript poll timed out: " + str(error),
        }

    if poll_proc.returncode != 0:
        stderr = (poll_proc.stderr or "").strip()
        error_kind = classify_osascript_error(stderr)
        state = (
            "permission_error"
            if error_kind in ("apple_events_js_disabled", "automation_denied")
            else "error"
        )
        return {
            "state": state,
            "injected": 0,
            "delivered": 0,
            "error_kind": error_kind,
            "stderr": stderr,
        }

    poll_state, rows = parse_poll_output(poll_proc.stdout)
    if poll_state in ("safari_closed", "no_youtube", "idle"):
        return {
            "state": poll_state,
            "injected": 0,
            "delivered": 0,
            "error_kind": None,
            "stderr": "",
        }

    injected = 0
    delivered = 0
    for row in rows:
        win_id = str(row["window_id"])
        tab_idx = str(row["tab_index"])
        result_text = row["result"]

        if result_text == "LOADING":
            continue

        if result_text == "NEEDS_INJECT":
            if not is_safari_running():
                return {
                    "state": "safari_closed",
                    "injected": injected,
                    "delivered": delivered,
                    "error_kind": None,
                    "stderr": "",
                }
            try:
                inject_proc = run_osascript(
                    INJECT_APPLESCRIPT,
                    args=[win_id, tab_idx, bundle_js],
                )
            except subprocess.TimeoutExpired as error:
                if log_fn is not None:
                    log_fn(f"[{_format_timestamp()}] Inject timed out for tab {win_id}:{tab_idx}: {error}")
                continue

            if inject_proc.returncode != 0:
                stderr = (inject_proc.stderr or "").strip()
                error_kind = classify_osascript_error(stderr)
                if error_kind in ("apple_events_js_disabled", "automation_denied"):
                    return {
                        "state": "permission_error",
                        "injected": injected,
                        "delivered": delivered,
                        "error_kind": error_kind,
                        "stderr": stderr,
                    }
                if log_fn is not None:
                    log_fn(f"[{_format_timestamp()}] Inject failed for tab {win_id}:{tab_idx}: {stderr}")
                continue

            if (inject_proc.stdout or "").strip() == "SAFARI_CLOSED":
                return {
                    "state": "safari_closed",
                    "injected": injected,
                    "delivered": delivered,
                    "error_kind": None,
                    "stderr": "",
                }

            injected += 1
            if log_fn is not None:
                log_fn(f"[{_format_timestamp()}] Injected Sponsor Skip into Safari tab {win_id}:{tab_idx}")
            continue

        try:
            payload = json.loads(result_text)
        except json.JSONDecodeError:
            continue

        if not isinstance(payload, dict):
            continue

        events = payload.get("events")
        if isinstance(events, list) and events:
            _log_status_events(events, log_fn)

        requests = payload.get("requests")
        if not isinstance(requests, list) or not requests:
            continue

        deliveries = handle_tab_requests(requests, use_cache=use_cache, db_path=db_path)
        js_call = encode_delivery_js(deliveries)
        if not is_safari_running():
            return {
                "state": "safari_closed",
                "injected": injected,
                "delivered": delivered,
                "error_kind": None,
                "stderr": "",
            }
        try:
            deliver_proc = run_osascript(
                DELIVER_APPLESCRIPT,
                args=[win_id, tab_idx, js_call],
            )
        except subprocess.TimeoutExpired as error:
            if log_fn is not None:
                log_fn(f"[{_format_timestamp()}] Delivery timed out for tab {win_id}:{tab_idx}: {error}")
            continue

        if deliver_proc.returncode != 0:
            stderr = (deliver_proc.stderr or "").strip()
            error_kind = classify_osascript_error(stderr)
            if error_kind in ("apple_events_js_disabled", "automation_denied"):
                return {
                    "state": "permission_error",
                    "injected": injected,
                    "delivered": delivered,
                    "error_kind": error_kind,
                    "stderr": stderr,
                }
            if log_fn is not None:
                log_fn(f"[{_format_timestamp()}] Delivery failed for tab {win_id}:{tab_idx}: {stderr}")
            continue

        if (deliver_proc.stdout or "").strip() == "SAFARI_CLOSED":
            return {
                "state": "safari_closed",
                "injected": injected,
                "delivered": delivered,
                "error_kind": None,
                "stderr": "",
            }

        delivered += len(deliveries)

    return {
        "state": "active",
        "injected": injected,
        "delivered": delivered,
        "error_kind": None,
        "stderr": "",
    }


def generate_launchd_plist(
    python_executable: str | Path | None = None,
    script_path: str | Path | None = None,
    log_path: str | Path | None = None,
) -> bytes:
    """Generate the macOS launchd LaunchAgent XML plist bytes."""
    resolved_python = str(python_executable or sys.executable)
    resolved_script = str(Path(script_path).resolve() if script_path is not None else Path(__file__).resolve())
    resolved_log = str(log_path or DEFAULT_LOG_PATH)

    plist_dict = {
        "Label": LAUNCH_AGENT_LABEL,
        "ProgramArguments": [resolved_python, resolved_script],
        "WorkingDirectory": str(ROOT_DIR),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "StandardOutPath": resolved_log,
        "StandardErrorPath": resolved_log,
    }
    return plistlib.dumps(plist_dict, fmt=plistlib.FMT_XML)


def install_autostart(
    plist_path: Path = DEFAULT_PLIST_PATH,
    python_executable: str | Path | None = None,
    script_path: str | Path | None = None,
    log_path: Path = DEFAULT_LOG_PATH,
    run_launchctl: bool = True,
) -> Path:
    """Install the launchd LaunchAgent plist and optionally bootstrap it via launchctl."""
    target_plist = Path(plist_path)
    target_log = Path(log_path)
    target_plist.parent.mkdir(parents=True, exist_ok=True)
    target_log.parent.mkdir(parents=True, exist_ok=True)

    plist_bytes = generate_launchd_plist(
        python_executable=python_executable,
        script_path=script_path,
        log_path=target_log,
    )
    target_plist.write_bytes(plist_bytes)

    if run_launchctl:
        uid = os.getuid()
        domain_target = f"gui/{uid}/{LAUNCH_AGENT_LABEL}"
        subprocess.run(
            ["/bin/launchctl", "bootout", domain_target],
            capture_output=True,
            text=True,
            check=False,
        )
        boot = subprocess.run(
            ["/bin/launchctl", "bootstrap", f"gui/{uid}", str(target_plist)],
            capture_output=True,
            text=True,
            check=False,
        )
        if boot.returncode != 0:
            load = subprocess.run(
                ["/bin/launchctl", "load", "-w", str(target_plist)],
                capture_output=True,
                text=True,
                check=False,
            )
            if load.returncode != 0:
                boot_err = (boot.stderr or boot.stdout or "").strip() or "no output"
                load_err = (load.stderr or load.stdout or "").strip() or "no output"
                raise RuntimeError(
                    f"Wrote plist to {target_plist}, but launchctl failed to load LaunchAgent "
                    f"(bootstrap exit {boot.returncode}: {boot_err}; "
                    f"load -w exit {load.returncode}: {load_err})"
                )

    return target_plist


def uninstall_autostart(
    plist_path: Path = DEFAULT_PLIST_PATH,
    run_launchctl: bool = True,
) -> bool:
    """Unload and remove the launchd LaunchAgent plist. Returns True if a file was removed."""
    target_plist = Path(plist_path)
    if run_launchctl:
        uid = os.getuid()
        bootout = subprocess.run(
            ["/bin/launchctl", "bootout", f"gui/{uid}/{LAUNCH_AGENT_LABEL}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if bootout.returncode != 0 and target_plist.exists():
            subprocess.run(
                ["/bin/launchctl", "unload", str(target_plist)],
                capture_output=True,
                text=True,
                check=False,
            )

    if target_plist.exists():
        target_plist.unlink()
        return True
    return False


def autostart_status(
    plist_path: Path = DEFAULT_PLIST_PATH,
    run_launchctl: bool = True,
) -> dict:
    """Return installation and launchd load status for the Safari LaunchAgent."""
    target_plist = Path(plist_path)
    installed = target_plist.exists()
    loaded = False
    if run_launchctl:
        uid = os.getuid()
        proc = subprocess.run(
            ["/bin/launchctl", "print", f"gui/{uid}/{LAUNCH_AGENT_LABEL}"],
            capture_output=True,
            text=True,
            check=False,
        )
        loaded = proc.returncode == 0
    return {
        "label": LAUNCH_AGENT_LABEL,
        "plist_path": str(target_plist),
        "log_path": str(DEFAULT_LOG_PATH),
        "installed": installed,
        "loaded": loaded,
    }


def _doctor_en_snippets() -> list[dict]:
    lines = [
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
    snippets: list[dict] = []
    for text, start in lines:
        snippets.append({"text": text, "start": start, "duration": 3.8})
    return snippets


def _doctor_de_snippets() -> list[dict]:
    lines = [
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
    snippets: list[dict] = []
    for text, start in lines:
        snippets.append({"text": text, "start": start, "duration": 3.8})
    return snippets


def run_doctor(skip_safari_ipc: bool = False) -> int:
    """Verify osascript, EN/DE JSON models, Safari JS bundle, and optional Safari IPC."""
    print("Sponsor Skip Safari companion diagnostics:")
    print(f"  Python: {sys.version.split()[0]} ({sys.executable})")

    osascript_path = Path("/usr/bin/osascript")
    if not osascript_path.exists():
        print("  [FAIL] /usr/bin/osascript not found (macOS required).")
        return 1
    print("  [OK] /usr/bin/osascript found")

    try:
        en_model = json_store_detector.load_json_model("en")
        de_model = json_store_detector.load_json_model("de")
    except Exception as error:
        print(f"  [FAIL] Could not load JSON models: {error}")
        return 1
    print(
        f"  [OK] JSON models loaded: {en_model.get('method', 'ml-v9')} "
        f"({len(en_model.get('features', {}))} features), "
        f"{de_model.get('method', 'ml-de-v8')} ({len(de_model.get('features', {}))} features)"
    )

    en_res = json_store_detector.detect_with_method(_doctor_en_snippets(), "en", video_duration=600.0)
    de_res = json_store_detector.detect_with_method(_doctor_de_snippets(), "de", video_duration=400.0)
    if en_res["method"] != "ml-v9" or len(en_res["segments"]) == 0:
        print(f"  [FAIL] EN self-test failed: {en_res}")
        return 1
    if de_res["method"] != "ml-de-v8" or len(de_res["segments"]) == 0:
        print(f"  [FAIL] DE self-test failed: {de_res}")
        return 1
    print(
        f"  [OK] Self-test passed: EN ({en_res['method']}, {len(en_res['segments'])} segment), "
        f"DE ({de_res['method']}, {len(de_res['segments'])} segment)"
    )

    try:
        bundle_js = build_safari_bundle()
    except Exception as error:
        print(f"  [FAIL] Could not build Safari JS bundle: {error}")
        return 1
    bundle_kb = len(bundle_js.encode("utf-8")) / 1024.0
    if "/*__SAFARI_SHIM_" in bundle_js:
        print("  [FAIL] Unreplaced placeholder marker left in Safari JS bundle.")
        return 1
    print(f"  [OK] Safari JS bundle built ({bundle_kb:.1f} KB)")

    if skip_safari_ipc:
        print("  [SKIP] Safari AppleEvents check skipped (--skip-safari-ipc)")
        return 0

    if not is_safari_running():
        print("  [INFO] Safari is not running (not auto-launching). Open Safari and re-run --check to test IPC.")
        return 0

    try:
        poll_proc = run_osascript(POLL_APPLESCRIPT)
    except subprocess.TimeoutExpired as error:
        print(f"  [FAIL] Safari AppleEvents check timed out: {error}")
        return 1

    if poll_proc.returncode != 0:
        stderr = (poll_proc.stderr or "").strip()
        error_kind = classify_osascript_error(stderr)
        print(f"  [FAIL] Safari AppleEvents error ({error_kind}): {stderr}")
        print(format_permission_help(error_kind))
        return 1

    poll_state, rows = parse_poll_output(poll_proc.stdout)
    if poll_state == "safari_closed":
        print("  [INFO] Safari is not running (not auto-launching). Open Safari and re-run --check to test IPC.")
        return 0
    print(f"  [OK] Safari AppleEvents reachable (state={poll_state}, active_rows={len(rows)})")
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Sponsor Skip natively in macOS Safari via AppleEvents (zero extension).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run diagnostics (osascript, EN/DE ML self-test, bundle build, Safari IPC).",
    )
    parser.add_argument(
        "--skip-safari-ipc",
        action="store_true",
        help="Used with --check to skip live Safari AppleEvents communication.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single discovery/injection/detection cycle and exit.",
    )
    parser.add_argument(
        "--print-bundle",
        action="store_true",
        help="Print the assembled Safari injection JavaScript bundle to stdout and exit.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.5,
        help="Polling interval in seconds when YouTube tabs are active (default: 0.5).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable reading from and writing to the SQLite cache.",
    )
    parser.add_argument(
        "--cache-db",
        type=Path,
        default=None,
        help="Custom SQLite cache file path (default: backend/cache.sqlite3).",
    )
    parser.add_argument(
        "--install-autostart",
        action="store_true",
        help="Install and start the macOS launchd LaunchAgent for automatic login startup.",
    )
    parser.add_argument(
        "--uninstall-autostart",
        action="store_true",
        help="Unload and remove the macOS launchd LaunchAgent.",
    )
    parser.add_argument(
        "--autostart-status",
        action="store_true",
        help="Print whether the macOS launchd LaunchAgent is installed and running.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.print_bundle:
        sys.stdout.write(build_safari_bundle())
        return 0

    if args.check:
        return run_doctor(skip_safari_ipc=args.skip_safari_ipc)

    if args.install_autostart:
        try:
            plist_path = install_autostart()
        except (RuntimeError, OSError) as error:
            print(f"Failed to install LaunchAgent: {error}", file=sys.stderr)
            return 1
        print(f"Installed LaunchAgent: {plist_path}")
        print(f"Logs: {DEFAULT_LOG_PATH}")
        return 0

    if args.uninstall_autostart:
        removed = uninstall_autostart()
        if removed:
            print(f"Removed LaunchAgent: {DEFAULT_PLIST_PATH}")
        else:
            print(f"LaunchAgent not installed ({DEFAULT_PLIST_PATH}).")
        return 0

    if args.autostart_status:
        info = autostart_status()
        print(f"Label:     {info['label']}")
        print(f"Plist:     {info['plist_path']}")
        print(f"Installed: {info['installed']}")
        print(f"Loaded:    {info['loaded']}")
        print(f"Logs:      {info['log_path']}")
        return 0

    bundle_js = build_safari_bundle()
    use_cache = not args.no_cache
    db_path = args.cache_db

    if args.once:
        result = run_cycle(bundle_js, use_cache=use_cache, db_path=db_path)
        if result["state"] == "permission_error":
            print(format_permission_help(result["error_kind"] or "other"), file=sys.stderr)
            return 1
        if result["state"] == "error":
            print(f"Safari companion error: {result['stderr']}", file=sys.stderr)
            return 1
        return 0

    stop_requested = False

    def _handle_stop(signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    print(
        f"[{_format_timestamp()}] Sponsor Skip Safari companion running "
        f"(interval={args.interval:.2f}s, cache={'on' if use_cache else 'off'}). Press Ctrl+C to stop.",
        flush=True,
    )

    last_permission_log: float | None = None
    last_permission_kind: str | None = None
    while not stop_requested:
        result = run_cycle(bundle_js, use_cache=use_cache, db_path=db_path)
        state = result["state"]

        if state == "permission_error":
            error_kind = result["error_kind"] or "other"
            now = time.monotonic()
            if (
                last_permission_log is None
                or error_kind != last_permission_kind
                or (now - last_permission_log) >= PERMISSION_LOG_THROTTLE_SECONDS
            ):
                last_permission_log = now
                last_permission_kind = error_kind
                print(format_permission_help(error_kind), file=sys.stderr, flush=True)
            sleep_seconds = 2.5
        elif state == "error":
            print(f"[{_format_timestamp()}] osascript error: {result['stderr']}", file=sys.stderr, flush=True)
            sleep_seconds = 2.5
        elif state == "safari_closed":
            sleep_seconds = 2.5
        elif state == "no_youtube":
            last_permission_log = None
            last_permission_kind = None
            sleep_seconds = 1.2
        elif result["injected"] > 0:
            last_permission_log = None
            last_permission_kind = None
            sleep_seconds = 0.25
        else:
            last_permission_log = None
            last_permission_kind = None
            sleep_seconds = max(0.1, float(args.interval))

        deadline = time.monotonic() + sleep_seconds
        while not stop_requested and time.monotonic() < deadline:
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))

    print(f"[{_format_timestamp()}] Sponsor Skip Safari companion stopped.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
