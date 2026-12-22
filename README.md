# Sponsor Skip

A Chrome extension (**v1.0.0**) that automatically detects paid sponsor segments in YouTube videos from their captions and shows a **"Skip sponsor"** button in the player—running **100% locally in your browser**.

**Website:** [kelianschulz.github.io/sponsor-skip](https://kelianschulz.github.io/sponsor-skip/) · **Download:** [Release v1.0.0](https://github.com/KelianSchulz/sponsor-skip/releases/tag/v1.0.0) · **Privacy Policy:** [Privacy Policy](https://kelianschulz.github.io/sponsor-skip/privacy-policy.html) · **Developer Docs:** [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)

## What it does

Sponsor Skip reads a YouTube video's captions in your browser to find paid sponsor reads automatically. Unlike crowdsourced tools such as [SponsorBlock](https://sponsor.ajay.app), it does not wait for someone to watch the video and submit timestamps first—so it works on brand-new uploads and smaller channels as long as the video has captions.

### How the button works

- While a detected sponsor read is playing, a **"Skip sponsor · XX s"** button appears in the bottom-right corner of the YouTube player, showing how many seconds remain in the segment.
- **One click jumps to the end** of the sponsor segment. Sponsor Skip **never** skips automatically—you always stay in control.
- **Only shown when confident:** Detection is tuned conservatively so the button stays quiet during normal content instead of popping up constantly. Segment ends are also tuned conservatively so skipping prefers leaving a second of ad rather than jumping past the sponsor into real video content.
- Explicit sponsor chapters set by creators (such as *"Sponsor"*, *"Werbung"*, or *"Ad Read"*) are recognized directly.
- Click the **Sponsor Skip** icon in Chrome's toolbar to toggle the extension on/off or view the detected timestamps for the current video.

## Installation (Chrome)

1. Build the standalone Store package locally (requires Node.js 20+):
   ```bash
   npm run build:store
   ```
   This creates `dist/store/` and `dist/sponsor-skip-store.zip` (1.25 MB). *(If you downloaded a release ZIP, unzip it to a folder instead.)*
2. Open `chrome://extensions` in Google Chrome.
3. Enable **Developer mode** (top right).
4. Click **Load unpacked** and select the `dist/store/` folder (or the unzipped release folder).
5. Open any YouTube video with captions—no server, account, or configuration is required.

## Safari (macOS)

Sponsor Skip also runs in **Safari on macOS** (v1.1.0) — without a Safari extension, Xcode, or an Apple Developer account. A small background program (plain Python standard library, nothing installed via `pip`) injects the **same, unmodified** button code into your YouTube tabs and runs the **same** local models as the Chrome extension (`ml-v9` for English, `ml-de-v8` for German, `keyword-v8` for other languages). Like the Chrome extension, it never sends anything to a developer server; all YouTube requests happen inside the YouTube page itself.

### Install (3 commands)

Requirements: macOS with Safari and Python ≥ 3.9. The installer prefers Apple's `/usr/bin/python3` (Command Line Tools) and otherwise uses `python3` from your `PATH`. No `sudo` needed.

```bash
git clone https://github.com/KelianSchulz/sponsor-skip.git
cd sponsor-skip
./safari/install.sh
```

*Alternatively, download `sponsor-skip-safari-1.1.0.zip` from [Release v1.1.0](https://github.com/KelianSchulz/sponsor-skip/releases/tag/v1.1.0), unzip it, `cd sponsor-skip-safari-1.1.0`, and run `./safari/install.sh`.*

The installer copies the program to `~/Library/Application Support/sponsor-skip-safari/`, runs a self-check, and registers a LaunchAgent so the companion starts automatically at login (and restarts if it crashes). It never launches Safari by itself—it only becomes active while Safari is running.

### Required Safari settings (one-time)

1. **Show the Develop menu.** Open **Safari → Settings…** (German: „Einstellungen…“, shortcut `⌘,`) and click the **Advanced** tab („Erweitert“, the gear icon on the far right of the toolbar).
   *What you see:* a settings window with a row of icons at the top; the Advanced page lists several checkboxes. At the very bottom, tick **"Show features for web developers"** („Funktionen für Web-Entwickler anzeigen“). A new **Develop** menu („Entwickler“) now appears in the menu bar between "Bookmarks" and "Window".
2. **Allow JavaScript from Apple Events.** Open the **Develop** menu („Entwickler“) and click **"Allow JavaScript from Apple Events"** („JavaScript von Apple-Events erlauben“).
   *What you see:* a dialog explaining that this allows other apps to run JavaScript in Safari; confirm with your macOS password or Touch ID. Afterwards the menu item shows a checkmark.
3. **Allow the companion to control Safari.** The first time the companion talks to Safari, macOS shows a prompt like *"“python3” wants access to control “Safari”. Allowing control will provide access to documents and data in “Safari”, and to perform actions within that app."* with the buttons **Don't Allow** / **Allow** („Nicht erlauben“ / „Erlauben“). Click **Allow**.
   *If you clicked "Don't Allow":* open **System Settings → Privacy & Security → Automation** („Systemeinstellungen → Datenschutz & Sicherheit → Automation“), expand the entry for `python3` and switch on the **Safari** toggle.

Then open any YouTube video with captions in Safari—the familiar **"Skip sponsor · XX s"** button appears in the player while a sponsor read is playing.

> [!WARNING]
> **„JavaScript von Apple-Events erlauben“ / "Allow JavaScript from Apple Events" is a global Safari setting.** While it is on, *every* program that you have granted Automation permission for Safari can run JavaScript in *any* open Safari tab—including pages where you are logged in, such as online banking or email.
> - Only grant Automation access to Safari to apps you trust.
> - Review the list regularly under **System Settings → Privacy & Security → Automation** („Datenschutz & Sicherheit → Automation“).
> - After uninstalling Sponsor Skip, **turn the setting off again** (Develop → "Allow JavaScript from Apple Events" → remove the checkmark).

### Uninstall

```bash
./safari/uninstall.sh
# or, if you no longer have the repository:
~/Library/Application\ Support/sponsor-skip-safari/app/safari/uninstall.sh
```

This stops the background agent and deletes its LaunchAgent file, the install folder (including the local cache), and the log folder—nothing is left behind. Remember to switch off "Allow JavaScript from Apple Events" afterwards (see warning above).

### Known limits (Safari)

- **macOS + Safari desktop only:** no Safari Web Extension, no iPhone/iPad.
- **Requires the global developer setting** described above.
- **Slightly delayed button:** the companion checks Safari every few seconds, so the button can appear ~1–3 s later than in Chrome (up to ~15 s after a full page reload).
- **Upgrading from the first Safari version** (`tools/safari_companion.py --install-autostart`): run `./safari/install.sh` or `./safari/uninstall.sh` once after `git pull`, see [`docs/SAFARI.md`](docs/SAFARI.md#upgrading-from-the-v10-companion-pr-64).
- **No popup or on/off toggle:** to pause it, run `launchctl bootout gui/$(id -u)/io.github.kelianschulz.sponsor-skip.safari` (it starts again at the next login), or uninstall.
- **Only `www.youtube.com`** pages that Safari has actually loaded (background tabs work; private windows were not tested).
- **After pausing or uninstalling**, tabs that are already open keep the button until they are reloaded.
- **Same YouTube dependency as Chrome:** if YouTube changes its page structure, the Safari version breaks the same way the extension does.
- **Not signed or notarized:** it is a script you run yourself—read it before installing if you like.

Architecture, CLI flags, logs and troubleshooting: [`docs/SAFARI.md`](docs/SAFARI.md).

## 100% local & private

- **Everything runs locally in Chrome:** Caption parsing, sponsor detection, and caching happen directly inside your browser.
- **No external servers & no data collection:** No accounts, no tracking, no analytics, and no telemetry. No video IDs, captions, or browsing history are ever sent to a developer server or third party.
- **Minimal local storage:** Only your on/off toggle and detected `{start, end}` timestamps for up to 200 recent videos are cached locally in `chrome.storage.local` so reloads are instant. Raw transcripts are never saved.
- Full details: [Privacy Policy](https://kelianschulz.github.io/sponsor-skip/privacy-policy.html) (`docs/privacy-policy.html`).

## Supported languages

- **English (`en`):** Full support via a dedicated local machine-learning + sequence model.
- **German (`de`):** Full support via a dedicated local machine-learning + sequence model.
- **Other languages:** Limited support via a rule-based fallback (detects explicit sponsor chapters and common English/German sponsor phrases, but misses most native-language reads).

## Known limitations

- **Captions required:** Videos without subtitles/captions cannot be analyzed. YouTube Shorts and livestreams are skipped automatically.
- **Not every sponsor is caught:** Because the button only appears when the detector is confident, quieter or native-sounding sponsor reads can be missed (on independent test videos, roughly half of English and three quarters of German sponsor reads are detected cleanly).
- **Occasional boundary errors:** Jump targets are conservative, but seamless transitions from a sponsor read into a closely related product discussion—or short sponsor reads right at `0:00`—can occasionally jump too far.
- **YouTube player changes:** When subtitles are turned off in the YouTube player, the extension retrieves the video's caption track directly from YouTube's internal player API (including its Android client endpoint). Unannounced YouTube changes can temporarily affect caption loading.

## Licenses & attribution (non-commercial)

- **Source code:** [MIT License](LICENSE).
- **Training labels:** Derived from [SponsorBlock](https://sponsor.ajay.app) data, licensed under [**CC BY-NC-SA 4.0**](https://creativecommons.org/licenses/by-nc-sa/4.0/) (Attribution, Non-Commercial, Share-Alike).
- **External caption dataset:** Derived from [ScriptSmith/sponsorblock-youtube-metadata-2024](https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024), licensed under [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/) (Attribution).
- **Non-commercial distribution:** Because the bundled detection models are derived from SponsorBlock labels, the models and packaged extension are strictly **non-commercial (`CC BY-NC-SA 4.0`)**, with attribution and share-alike required.

---

**For developers & technical details:** See [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) for the browser architecture, caption sources, development history (`v1`–`v9`), datasets, independent evaluation tables and charts (`docs/results.png`), and local test commands.
