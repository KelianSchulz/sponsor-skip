# Sponsor Skip for Safari (macOS)

Run Sponsor Skip natively in **Safari on macOS** straight from a cloned GitHub repository — **zero browser extension, zero Xcode, zero $99/year Apple Developer Account, and zero `pip install` or `npm install`**.

It uses the exact same caption extraction, player **"Skip sponsor · XX s"** button UI, and local ML models (`ml-v9.json` for English, `ml-de-v8.json` for German, `keyword-v8` fallback) as the Chrome extension, powered by macOS's built-in Python 3 standard library and AppleEvents (`osascript`).

**Main docs:** [`README.md`](../README.md) · **Architecture & Evaluation:** [`docs/DEVELOPMENT.md`](DEVELOPMENT.md) · **Privacy Policy:** [`docs/privacy-policy.html`](privacy-policy.html)

---

## One-time Safari setting (DE / EN)

> [!IMPORTANT]
> Enable this **once** in Safari (confirmed with Touch ID or your macOS password):
>
> - **Deutsch:** **Safari → Einstellungen (`⌘,`) → Erweitert → „Funktionen für Web-Entwickler anzeigen“**, dann Menüleiste **Entwickler → „JavaScript von Apple-Events erlauben“** aktivieren.
> - **English:** **Safari → Settings (`⌘,`) → Advanced → "Show features for web developers"**, then menu bar **Develop → "Allow JavaScript from Apple Events"**.

**Why this beats unsigned Xcode Safari Web Extensions:** Apple automatically resets Safari's *"Allow Unsigned Extensions"* toggle on every Safari restart unless you pay $99/year to sign and notarize a macOS app bundle in Xcode. By contrast, *"Allow JavaScript from Apple Events"* stays enabled permanently across restarts after a single Touch ID / password confirmation.

---

## Quickstart (3 steps)

**Requirements:** macOS with Safari and built-in `python3` (`/usr/bin/python3` 3.9+ or newer — no virtual environment or third-party packages required).

1. **Clone the repository:**
   ```bash
   git clone https://github.com/KelianSchulz/sponsor-skip.git && cd sponsor-skip
   ```
2. **Enable the one-time Safari Develop setting** shown above (*"Allow JavaScript from Apple Events"* / *„JavaScript von Apple-Events erlauben“*).
3. **Verify your setup and start the companion:**
   ```bash
   python3 tools/safari_companion.py --check   # or: npm run safari:check
   python3 tools/safari_companion.py           # or: npm run safari
   ```

Open any YouTube video with captions in Safari. Whenever a sponsor read plays, the **"Skip sponsor · XX s"** button appears in the bottom-right corner of the player—one click jumps to the end of the sponsor segment, and Sponsor Skip never auto-skips.

To run it automatically in the background whenever you log in to macOS, install the optional `launchd` LaunchAgent:

```bash
python3 tools/safari_companion.py --install-autostart
```

---

## How it works

```mermaid
flowchart LR
    TAB["Safari YouTube Tab<br/>(page_bridge.js + transcript.js + content.js)"]
    AE["macOS AppleEvents<br/>(osascript)"]
    COMP["tools/safari_companion.py"]
    DET["backend/json_store_detector.py<br/>(ml-v9.json & ml-de-v8.json)"]
    CACHE[("backend/cache.sqlite3")]

    TAB -->|"captions, chapters & video state"| AE
    AE -->|"injected runtime bundle & segments"| TAB
    AE <-->|"do JavaScript"| COMP
    COMP -->|"cache miss"| DET
    DET -->|"detected {start, end}"| COMP
    COMP <-->|"cached {start, end}"| CACHE
```

1. **Injection into active YouTube tabs:** `tools/safari_companion.py` bundles the existing browser runtime scripts (`extension/page_bridge.js`, `extension/transcript.js`, `extension/content.js`, and `extension/content.css`) with a small Safari bridge and injects them into open `youtube.com/watch` tabs via `osascript`.
2. **Local ML detection in pure Python stdlib:** When a tab extracts captions and YouTube chapter metadata, the companion pulls the transcript payload over AppleEvents and runs `backend/json_store_detector.py`, which loads `extension/models/ml-v9.json` (English) and `extension/models/ml-de-v8.json` (German) directly with the Python standard library—producing exact parity with the Chrome extension's `extension/detector.js` without `scikit-learn` or `numpy`.
3. **Instant repeat loads via SQLite:** Detected `{start, end}` timestamps and video language are cached locally in `backend/cache.sqlite3` so revisiting or reloading a video needs no re-analysis.

### Why AppleEvents instead of a local HTTP server?

You might wonder why Sponsor Skip uses AppleEvents rather than having a script on `youtube.com` call a local `http://127.0.0.1` server:

- **Safari's strict Mixed-Content blocking:** Unlike Chromium, Safari strictly blocks requests from an `https://www.youtube.com` page to an insecure `http://localhost` / `http://127.0.0.1` endpoint.
- **YouTube's Content Security Policy (CSP):** YouTube's `connect-src` directives restrict page-context `fetch`, `XHR`, and WebSocket connections to YouTube/Google origins.
- **No HTTPS proxy or Root CA required:** Bypassing Mixed Content over the network would require running a local HTTPS server with a self-signed certificate and trusting a custom Root CA in macOS Keychain. AppleEvents (`do JavaScript`) communicates with Safari tabs out-of-band through macOS Automation instead of over the browser network stack—completely avoiding both Mixed-Content errors and YouTube's CSP with **no local server port, no proxy, and no custom Root CA**.

---

## CLI reference

All commands run with macOS's built-in `python3` from the repository root:

| Command / Flag | Description |
|---|---|
| `python3 tools/safari_companion.py` | Start the live companion loop (shortcut: `npm run safari`). |
| `--check` | Run diagnostics: verifies `osascript`, runs EN/DE ML model self-tests, checks runtime bundle build, and tests Safari AppleEvents access (shortcut: `npm run safari:check`). |
| `--once` | Run a single discovery/injection/detection cycle across open Safari YouTube tabs and exit. |
| `--interval <seconds>` | Polling interval while YouTube tabs are active (default: `0.5`). |
| `--no-cache` | Disable reading from and writing to the SQLite cache for the current run. |
| `--cache-db <path>` | Use a custom SQLite cache file path instead of the default `backend/cache.sqlite3`. |
| `--install-autostart` | Install and start the macOS `launchd` LaunchAgent (`io.github.kelianschulz.sponsor-skip.safari`). Logs are written to `~/Library/Logs/SponsorSkip-Safari.log`. |
| `--uninstall-autostart` | Unload and remove the `io.github.kelianschulz.sponsor-skip.safari` LaunchAgent. |
| `--autostart-status` | Show whether the `launchd` LaunchAgent is installed and currently running. |

### Examples

```bash
# Run full diagnostics before first use
python3 tools/safari_companion.py --check

# Poll every 1.0 s instead of 0.5 s, without writing to the SQLite cache
python3 tools/safari_companion.py --interval 1.0 --no-cache

# Run a single pass (useful for scripting or quick checks)
python3 tools/safari_companion.py --once

# Manage automatic background startup at macOS login
python3 tools/safari_companion.py --install-autostart
python3 tools/safari_companion.py --autostart-status
python3 tools/safari_companion.py --uninstall-autostart
```

---

## Privacy & safety guarantees

- **Never auto-launches Safari:** Before issuing any AppleEvent, the companion checks `pgrep -x Safari`. When Safari is not running, the companion (including the login LaunchAgent) stays idle and never opens Safari on its own.
- **Never touches `window.chrome`:** The injected Safari bridge does not create or polyfill `window.chrome`, keeping YouTube's page environment clean and isolated.
- **Raw transcripts are never written to disk:** Captions exist only in memory during detection. `backend/cache.sqlite3` stores only `{video_id, method, segments_json, created_at}` (start/end timestamps) and the detected language code—never raw caption text.
- **Zero external server calls from Python:** `tools/safari_companion.py` and `backend/json_store_detector.py` perform 100% offline inference against the local model files (`extension/models/ml-v9.json`, `extension/models/ml-de-v8.json`). No video IDs, transcripts, or telemetry ever leave your Mac to a developer server or third party.
- **Licenses:** Source code is licensed under the [MIT License](../LICENSE). Because the bundled models (`ml-v9.json`, `ml-de-v8.json`) are derived from [SponsorBlock](https://sponsor.ajay.app) labels, the models are licensed under [**CC BY-NC-SA 4.0**](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial, attribution, share-alike).

---

## Troubleshooting

### 1. Safari blocks `do JavaScript` ("Allow JavaScript from Apple Events")

If `--check` reports that Safari rejected JavaScript from Apple Events:

1. Open **Safari → Settings (`⌘,`) → Advanced** (*Einstellungen → Erweitert*) and make sure **"Show features for web developers"** (*„Funktionen für Web-Entwickler anzeigen“*) is checked.
2. In Safari's top menu bar, click **Develop → Allow JavaScript from Apple Events** (*Entwickler → „JavaScript von Apple-Events erlauben“*) and confirm with Touch ID or your password.
3. Re-run `python3 tools/safari_companion.py --check`.

### 2. macOS Automation permission error (`-1743`)

If `osascript` fails with error `-1743` (*"Not authorized to send Apple events to Safari"* / *„Keine Berechtigung zum Senden von Apple-Events an Safari“*):

1. Open **System Settings → Privacy & Security → Automation** (German: **Systemeinstellungen → Datenschutz & Sicherheit → Automation**).
2. Expand your terminal app (e.g., **Terminal**, **iTerm**, **VS Code**, or **Python** when using LaunchAgent) and enable the toggle for **Safari**.
3. Re-run `python3 tools/safari_companion.py --check`.

*(If macOS previously cached a denial and does not show the entry or prompt again, you can reset Automation permissions for your terminal with `tccutil reset AppleEvents` and re-run `--check`.)*

### 3. Checking diagnostics and LaunchAgent logs

- **Live diagnostics:** Run `python3 tools/safari_companion.py --check` to verify `osascript`, EN/DE ML self-tests, bundle assembly, and live Safari AppleEvents communication in one command.
- **LaunchAgent status & logs:**
  ```bash
  python3 tools/safari_companion.py --autostart-status
  tail -n 50 ~/Library/Logs/SponsorSkip-Safari.log
  ```
- **No button appearing on a video:** Confirm the video has captions (YouTube Shorts and livestreams are skipped automatically), and note that Sponsor Skip only shows the button when the local model is confident. If you started the companion while a YouTube video was already open, refreshing the tab once ensures the caption hooks attach cleanly from the start.
