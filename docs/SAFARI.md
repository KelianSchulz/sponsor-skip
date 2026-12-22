# Sponsor Skip for Safari (macOS) — v1.1.1

Sponsor Skip runs in **Safari on macOS** without a Safari Web Extension, without Xcode, and without an Apple Developer account. A small background program (the *companion*) talks to Safari via Apple Events, injects the **unmodified** Chrome extension UI code into YouTube tabs, and runs the **same exported JSON models** as the Chrome extension in plain Python.

**User guide (install, Safari settings, security warning, uninstall):** [`README.md` → Safari (macOS)](../README.md#safari-macos) · **Architecture & evaluation of the models:** [`docs/DEVELOPMENT.md`](DEVELOPMENT.md) · **Privacy Policy:** [`docs/privacy-policy.html`](privacy-policy.html)

> [!WARNING]
> The companion needs Safari's **"Allow JavaScript from Apple Events"** („JavaScript von Apple-Events erlauben“) setting. This is a **global** setting: while it is on, *every* program with Automation permission for Safari can run JavaScript in *any* open Safari tab, including logged-in banking or mail pages. Only grant Automation access to trusted apps, review **System Settings → Privacy & Security → Automation** („Datenschutz & Sicherheit → Automation“), and turn the setting off again after uninstalling.

---

## Contents

- [Install & uninstall (short)](#install--uninstall-short)
- [Architecture](#architecture)
- [Why these decisions](#why-these-decisions)
- [CPU and polling budget](#cpu-and-polling-budget)
- [Files](#files)
- [CLI reference](#cli-reference)
- [Troubleshooting](#troubleshooting)
- [Building a release ZIP](#building-a-release-zip)
- [Known limits](#known-limits)

---

## Install & uninstall (short)

```bash
git clone https://github.com/KelianSchulz/sponsor-skip.git
cd sponsor-skip
./safari/install.sh          # no sudo; needs Python >= 3.9 (macOS /usr/bin/python3 works)
```

Or download `sponsor-skip-safari-1.1.1.zip` from [Release v1.1.1](https://github.com/KelianSchulz/sponsor-skip/releases/tag/v1.1.1), unzip, `cd sponsor-skip-safari-1.1.1`, `./safari/install.sh`.

`install.sh` does the following:

1. Copies every file listed in `safari/MANIFEST` to `~/Library/Application Support/sponsor-skip-safari/app/` (keeping the repo-relative layout, so `app/backend/…`, `app/extension/…`, `app/safari/…`).
2. Creates a private virtual environment `~/Library/Application Support/sponsor-skip-safari/venv/`. Nothing is `pip`-installed; the venv only pins *which* Python interpreter the LaunchAgent uses.
3. Runs a self-check (`--check`) of the installed copy.
4. Writes the LaunchAgent `~/Library/LaunchAgents/io.github.kelianschulz.sponsor-skip.safari.plist` (`RunAtLoad`, restart on crash) and loads it with `launchctl`.

Uninstall (removes the LaunchAgent, the install folder including the cache, and the log folder):

```bash
./safari/uninstall.sh
# or without the repository:
~/Library/Application\ Support/sponsor-skip-safari/app/safari/uninstall.sh
```

Then switch off **Develop → "Allow JavaScript from Apple Events"** again.

| What | Where |
|---|---|
| Installed program | `~/Library/Application Support/sponsor-skip-safari/app/` |
| Python venv (stdlib only) | `~/Library/Application Support/sponsor-skip-safari/venv/` |
| Segment cache (SQLite) | `~/Library/Application Support/sponsor-skip-safari/cache.sqlite3` |
| Logs | `~/Library/Logs/sponsor-skip/safari.log` (companion; rotated, max 3 × 1 MB; contains timestamps, tab numbers, **video IDs**, detection status and segments, errors; never full URLs, search queries, captions or cookies), `~/Library/Logs/sponsor-skip/launchd.log` (stdout/stderr captured by launchd) |
| LaunchAgent | `~/Library/LaunchAgents/io.github.kelianschulz.sponsor-skip.safari.plist` (label `io.github.kelianschulz.sponsor-skip.safari`) |

---

## Architecture

```
 ┌──────────────────────────── Safari ───────────────────────────────┐
 │  YouTube watch tab (www.youtube.com/watch?v=…)                     │
 │  ┌──────────────────────────────────────────────────────────────┐ │
 │  │ injected once per page (guard window.__SPONSOR_SKIP_SAFARI__)│ │
 │  │  page_bridge.js  ── same-origin fetch, credentials "omit" ──► YouTube
 │  │  transcript.js      (captions, chapters, duration)           │ │
 │  │  content.js + content.css  ("Skip sponsor · XX s" button)    │ │
 │  │  bridge_shim.js  (replaces chrome.runtime messaging:         │ │
 │  │                   queues detection requests, receives        │ │
 │  │                   segments)                                  │ │
 │  └──────────────────────────────────────────────────────────────┘ │
 └───────────────▲───────────────────────────────────────────────────┘
                 │ Apple Events ("do JavaScript", tab URL list)
 ┌───────────────┴───────────────────────────────────────────────────┐
 │ osascript -l JavaScript safari_bridge.jxa.js   (ONE long-running  │
 │                                                  process)         │
 └───────────────▲───────────────────────────────────────────────────┘
                 │ JSON lines on stdin / stdout
 ┌───────────────┴───────────────────────────────────────────────────┐
 │ sponsor_skip_safari.py  (daemon, started by launchd)              │
 │   poll tab URLs → inject bundle → collect queued transcripts      │
 │        │                                   ▲                      │
 │        ▼                                   │ {start, end} segments│
 │   cache.sqlite3  ◄──miss──►  backend/json_store_detector.py       │
 │                              (ml-v9.json EN, ml-de-v8.json DE,    │
 │                               keyword-v8 other, chapter detection)│
 └───────────────────────────────────────────────────────────────────┘
```

Step by step:

1. **Poll tab URLs.** Every ~3 s the daemon asks Safari for the URLs of all open tabs (a single Apple Event). If Safari is not running, it does nothing and **never launches Safari**.
2. **Check changed YouTube tabs.** Only `https://www.youtube.com/` tabs (any page, so later in-app navigation to a video works) whose URL changed since the last poll get a small JavaScript check.
3. **Inject once.** If the bundle (`page_bridge.js` + `transcript.js` + `content.js` + `content.css` wrapped by `bridge_shim.js`) is not yet present, it is injected exactly once per page. The global flag `window.__SPONSOR_SKIP_SAFARI__` prevents double injection.
4. **Detection round trip.** The in-page code loads the captions itself (same-origin, youtube.com only; see [caption sources](DEVELOPMENT.md#caption-sources-and-android-innertube-fallback): own requests use `credentials: "omit"`, only the last-resort `get_transcript` fallback uses `credentials: "include"`) and the shim puts a detection request (transcript snippets + chapters) into a queue. The daemon picks it up, checks the SQLite cache, runs `backend/json_store_detector.py` on a miss, and delivers the `{start, end}` segments back into the page.
5. **Button.** `content.js` shows exactly the same **"Skip sponsor · XX s"** button as in Chrome.
6. **Navigation.** YouTube's in-app (SPA) navigation is handled by `content.js`'s own `yt-navigate-finish` listener, just like in Chrome. Full page reloads (which wipe the injected bundle) are caught by a slower periodic full sweep over all YouTube tabs.

---

## Why these decisions

- **Apple Events instead of a Safari Web Extension.** An unsigned Safari Web Extension built with Xcode needs "Allow Unsigned Extensions", which Safari resets on every restart; making it permanent requires a paid Apple Developer account for signing/notarization. "Allow JavaScript from Apple Events" stays on across restarts (with the security trade-off described above).
- **Apple Events instead of a local HTTP server.** A script on `https://www.youtube.com` cannot simply call `http://127.0.0.1`: Safari blocks this as mixed content, and YouTube's Content Security Policy (`connect-src`) restricts where the page may connect. Working around that would need a local HTTPS server with a self-signed certificate and a custom root CA in the Keychain. Apple Events reach the tab outside the browser's network stack, so there is no open port, no proxy and no certificate.
- **One long-running `osascript` process.** Spawning `osascript` for every poll costs a new process plus JavaScriptCore start-up each time. `safari_bridge.jxa.js` starts once and receives JSON lines on stdin from Python, so each poll is just one message (see the budget below).
- **Detection in Python, not in the page.** The two ML models are 3.9 MB of JSON. Running `extension/detector.js` inside the page would mean injecting them into *every* YouTube tab. The daemon loads them **once** in `backend/json_store_detector.py`, a stdlib-only evaluator of the very same JSON files. Bit-exact parity with `extension/detector.js` is enforced by existing tests (201/201 matching cases).
- **Unmodified extension files.** `content.js`, `transcript.js`, `page_bridge.js` and `content.css` are injected as-is; only `bridge_shim.js` replaces the `chrome.*` APIs they use. Fixes to the Chrome extension therefore apply to Safari automatically.
- **Python never contacts YouTube.** All YouTube requests run inside the page (same-origin), exactly as in the Chrome extension: `credentials: "omit"` for the player/caption requests, `credentials: "include"` only for the last-resort `get_transcript` fallback, so YouTube cookies only ever go to YouTube. The old server-side transcript fallback from PR #64 was removed, so there is no risk of your IP being rate-limited (HTTP 429) by background requests.
- **Own venv, stdlib only.** The venv makes the LaunchAgent independent of whichever `python3` is first on your `PATH` later, while still installing nothing from the internet.

---

## Upgrading from the v1.0 companion (PR #64)

The first Safari version was started with `python3 tools/safari_companion.py --install-autostart`. That file no longer exists, so after `git pull` its LaunchAgent would fail and be restarted by launchd every 10 s. Run **`./safari/install.sh`** (replaces it, same label) or **`./safari/uninstall.sh`** (removes it, including the old `~/Library/Logs/SponsorSkip-Safari.log`) once after pulling.

---

## CPU and polling budget

| Activity | How often | Cost |
|---|---|---|
| Tab URL poll (one Apple Event via the long-running bridge) | every 3 s while Safari runs (`INTERVAL_IDLE`) | ~9 ms CPU per poll |
| JavaScript check of a YouTube tab | every 1 s for 45 s after its URL changed or it sent a request (`INTERVAL_HOT`, `HOT_SECONDS`); stops early once `content.js` reports a final status | one `do JavaScript` call |
| Bundle injection | once per page load (guarded by `window.__SPONSOR_SKIP_SAFARI__`) | one 68 KB `do JavaScript` call |
| Detection (`json_store_detector.py`) | once per video, skipped on cache hit | models are loaded once at daemon start |
| Full sweep over all YouTube tabs | every 15 s (`SWEEP_SECONDS`) | catches page reloads (same URL, bundle gone) |
| Safari not running | one cheap `running()` check every 5 s | Safari is never launched |
| After an error (e.g. missing permission) | retry every 10 s, log once per minute | — |

Measured on the author's Mac (Dec 2026): daemon + bridge together used **0.43 % CPU** over 60 s with two YouTube tabs open (sweeps included). Safari's own work for the `do JavaScript` calls is not included in that number.

This polling is also why the button may appear ~1–3 s later than in Chrome after opening or switching a video, and up to ~15 s after a full page reload (same URL, so only the sweep notices it).

---

## Files

All Safari-specific code lives in `safari/`:

| Path | Responsibility |
|---|---|
| `safari/sponsor_skip_safari.py` | The daemon: polling, injection, detection round trip, SQLite cache, logging, CLI |
| `safari/safari_bridge.jxa.js` | Long-running `osascript -l JavaScript` process; reads JSON-line commands on stdin and talks to Safari via Apple Events |
| `safari/bridge_shim.js` | In-page shim that wraps the unmodified extension scripts and replaces `chrome.runtime` messaging with a request queue |
| `safari/install.sh` / `safari/uninstall.sh` | Per-user install/uninstall (no sudo), LaunchAgent management |
| `safari/build_release.sh` | Builds the release ZIP from `MANIFEST` |
| `safari/MANIFEST` | List of repo-relative files that make up the payload (used by `install.sh` and `build_release.sh`) |
| `safari/VERSION` | Companion version (`1.1.1`) |
| `safari/tests/` | Python tests (`test_companion.py`, run by pytest) and Node tests (`bridge_shim.test.js`) |

Reused from the rest of the repository (listed in `MANIFEST`): `backend/json_store_detector.py` and its helper modules, `backend/cache.py`, `extension/content.js`, `content.css`, `transcript.js`, `page_bridge.js`, and the models `extension/models/ml-v9.json` and `ml-de-v8.json`.

---

## CLI reference

Installed copy:

```bash
~/Library/Application\ Support/sponsor-skip-safari/venv/bin/python \
  ~/Library/Application\ Support/sponsor-skip-safari/app/safari/sponsor_skip_safari.py --check
```

From the repository root: `python3 safari/sponsor_skip_safari.py <flags>`.

| Flag | Description |
|---|---|
| `--check` | Self-check: model load and EN/DE detector self-test, bundle build, and (unless `--no-safari`) Apple Events access to Safari. Exits non-zero on failure. |
| `--no-safari` | Skip everything that talks to Safari (useful with `--check` in CI or before the Safari settings are enabled). |
| `--once` | Run a single poll/inject/detect cycle over the open Safari tabs and exit. |
| `--print-bundle` | Print the JavaScript bundle that would be injected into YouTube tabs and exit (for inspection). |
| `--daemon` | Run as the background service (what the LaunchAgent starts): logs to the log directory instead of the terminal. |
| `--data-dir <path>` | Directory for the SQLite cache and the single-instance lock file `companion.lock` (default: `~/Library/Application Support/sponsor-skip-safari`). |
| `--log-dir <path>` | Directory for `safari.log` (default: `~/Library/Logs/sponsor-skip`). |
| `--no-cache` | Do not read or write the SQLite cache for this run. |

Without `--once`, `--check` or `--print-bundle`, the program runs the polling loop in the foreground until `Ctrl+C`.

Pause / resume the background agent without uninstalling:

```bash
launchctl bootout gui/$(id -u)/io.github.kelianschulz.sponsor-skip.safari     # stop until next login
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/io.github.kelianschulz.sponsor-skip.safari.plist   # start again
```

`launchctl bootout` / `bootstrap` are the current launchd commands for unloading / loading an agent in your user session (`gui/<uid>`); `$(id -u)` inserts your numeric user ID.

---

## Troubleshooting

### Where are the logs?

```bash
tail -n 50 ~/Library/Logs/sponsor-skip/safari.log     # what the companion did
tail -n 50 ~/Library/Logs/sponsor-skip/launchd.log    # crashes / Python errors captured by launchd
launchctl print gui/$(id -u)/io.github.kelianschulz.sponsor-skip.safari | head -n 20   # is the agent loaded and running?
```

### "Allow JavaScript from Apple Events" is off

Symptom: `--check` or the log reports that Safari refuses JavaScript from Apple Events.

1. **Safari → Settings…** („Einstellungen…“, `⌘,`) → **Advanced** („Erweitert“) → tick **"Show features for web developers"** („Funktionen für Web-Entwickler anzeigen“).
2. Menu bar **Develop** („Entwickler“) → **"Allow JavaScript from Apple Events"** („JavaScript von Apple-Events erlauben“) → confirm with password / Touch ID.
3. Re-run the `--check` command above.

### Automation permission denied (error `-1743`)

Symptom: *"Not authorized to send Apple events to Safari"* („Keine Berechtigung zum Senden von Apple-Events an Safari“).

1. Open **System Settings → Privacy & Security → Automation** („Systemeinstellungen → Datenschutz & Sicherheit → Automation“).
2. Expand the entry for `python3` (when run by the LaunchAgent) or your terminal app (Terminal, iTerm, VS Code, … when run manually) and switch on **Safari**.
3. If no entry and no prompt appears because macOS remembered an earlier "Don't Allow", reset the decision with `tccutil reset AppleEvents` (this resets Automation decisions for *all* apps) and run `--check` again to get the prompt.

### No button on a video

- The video needs captions; Shorts and livestreams are skipped, and the button only appears when the model is confident.
- Wait a few seconds (polling delay). After a full page reload it can take up to ~15 s until the next sweep re-injects the script.
- Check `safari.log` for the video ID: was the bundle injected, did a detection request arrive, how many segments were found?
- Run `python3 safari/sponsor_skip_safari.py --once` from the repository with a YouTube tab open to see one cycle in the terminal.

### The agent keeps restarting

Look at `launchd.log` for a Python traceback. A common cause is a Python older than 3.9; re-run `./safari/install.sh` after installing the Command Line Tools (`xcode-select --install`).

---

## Building a release ZIP

```bash
./safari/build_release.sh
```

Creates `sponsor-skip-safari-<VERSION>.zip` (currently `sponsor-skip-safari-1.1.1.zip`) containing a top-level folder `sponsor-skip-safari-<VERSION>/` with the files listed in `safari/MANIFEST` plus `LICENSE` and `README-SAFARI.txt`. Users unzip it, `cd` into the folder and run `./safari/install.sh`. Run the tests first (see [`DEVELOPMENT.md`](DEVELOPMENT.md#setup-building-and-testing-locally)).

---

## Known limits

- macOS + Safari desktop only (no Safari Web Extension, no iOS/iPadOS).
- Requires the global "Allow JavaScript from Apple Events" setting (see warning at the top).
- The button can appear ~1–3 s later than in Chrome because of polling (up to ~15 s after a full page reload).
- Private windows were not tested.
- After pausing or uninstalling, tabs that are already open keep the button until they are reloaded.
- No popup or on/off toggle; pause with `launchctl bootout …` (above) or uninstall.
- Only `www.youtube.com` pages; the tab must have loaded the page (background tabs work).
- If YouTube changes its page structure, it breaks the same way the Chrome extension does.
- Not signed or notarized: it is a script you run yourself.
- Models are derived from SponsorBlock labels and licensed **CC BY-NC-SA 4.0** (non-commercial); code is [MIT](../LICENSE).
