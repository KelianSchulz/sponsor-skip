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

### macOS / Safari (no browser extension)

Run Sponsor Skip directly in Safari on macOS with zero Xcode, zero $99 Apple Developer Account, and zero `pip`/`npm` installs (uses macOS's built-in Python 3 stdlib + AppleEvents):

1. Clone the repository:
   ```bash
   git clone https://github.com/KelianSchulz/sponsor-skip.git && cd sponsor-skip
   ```
2. Enable Safari's one-time Develop setting (**Safari → Settings (`⌘,`) → Advanced → "Show features for web developers"**, then **Develop → "Allow JavaScript from Apple Events"** / German: **Entwickler → „JavaScript von Apple-Events erlauben“**).
3. Start the Safari companion:
   ```bash
   python3 tools/safari_companion.py
   ```

See [`docs/SAFARI.md`](docs/SAFARI.md) for diagnostics (`--check`), optional login autostart (`launchd`), architecture details, and troubleshooting.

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
