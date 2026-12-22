# Sponsor Skip

Sponsor Skip detects paid sponsor segments in YouTube videos from their captions and shows a **"Skip sponsor · XX s"** button in the player. Detection runs **on your device**: no developer server, no account, no tracking.

- **Chrome:** extension in the [Chrome Web Store](https://chromewebstore.google.com/detail/sponsor-skip/fkfjglhdnkcpiolllnfmccglbhalhfnm) (v1.0.0)
- **Safari on macOS:** background program, **not an extension** ([Release v1.1.1](https://github.com/KelianSchulz/sponsor-skip/releases/tag/v1.1.1))

**Website:** [kelianschulz.github.io/sponsor-skip](https://kelianschulz.github.io/sponsor-skip/) · **Privacy Policy:** [privacy-policy.html](https://kelianschulz.github.io/sponsor-skip/privacy-policy.html) · **Developer docs:** [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)

## What it does

Sponsor Skip reads a video's captions to find sponsor reads automatically. Unlike crowdsourced tools such as [SponsorBlock](https://sponsor.ajay.app), it does not wait for someone to watch the video and submit timestamps first, so it also works on brand-new uploads and smaller channels, as long as the video has captions.

- While a detected sponsor read is playing, a **"Skip sponsor · XX s"** button appears in the bottom-right corner of the player and counts down the remaining seconds.
- **One click jumps to the end** of the segment. Sponsor Skip **never** skips on its own.
- The button only appears when the detector is confident. Segment ends are tuned conservatively, so a skip rather leaves a second of ad than jumping into real content.
- Explicit sponsor chapters set by creators (such as *"Sponsor"*, *"Werbung"*, *"Ad Read"*) are recognized directly.

### Languages

| Language | Detector |
|---|---|
| English | `ml-v9`: local ML model + sequence decoding |
| German | `ml-de-v8`: local ML model + sequence decoding |
| Other languages | `keyword-v8`: sponsor chapters and common English/German sponsor phrases (misses most native-language reads) |

## Install in Chrome

1. Open [Sponsor Skip in the Chrome Web Store](https://chromewebstore.google.com/detail/sponsor-skip/fkfjglhdnkcpiolllnfmccglbhalhfnm) and click **Add to Chrome**.
2. Open any YouTube video with captions.
3. Optional: click the Sponsor Skip icon in the toolbar to switch it on/off or to see the detected timestamps.

*Manual install:* download `sponsor-skip-store.zip` from [Release v1.0.0](https://github.com/KelianSchulz/sponsor-skip/releases/tag/v1.0.0) (or build it with `npm run build:store`), unzip it, open `chrome://extensions`, turn on **Developer mode** and click **Load unpacked**.

**Uninstall:** remove it in `chrome://extensions`. Chrome deletes its stored data with it.

## Safari (macOS)

> **Not an extension.** There is no Sponsor Skip extension for Safari. Instead, a small background program (Python standard library only, nothing installed via `pip`) runs on your Mac, starts at login, and adds the same button to YouTube in Safari through Apple Events. It uses the **same, unmodified** button code and the **same** models as the Chrome extension.

### Install (3 commands)

Requirements: macOS with Safari and Python ≥ 3.9. The installer prefers Apple's `/usr/bin/python3` (Command Line Tools) and otherwise uses `python3` from your `PATH`. No `sudo` needed.

Download `sponsor-skip-safari-1.1.1.zip` from [Release v1.1.1](https://github.com/KelianSchulz/sponsor-skip/releases/tag/v1.1.1), then in Terminal:

```bash
cd ~/Downloads
unzip sponsor-skip-safari-1.1.1.zip   # skip if Safari already unzipped it
cd sponsor-skip-safari-1.1.1 && ./safari/install.sh
```

*From a clone instead:* `git clone https://github.com/KelianSchulz/sponsor-skip.git && cd sponsor-skip && ./safari/install.sh`

The installer copies the program to `~/Library/Application Support/sponsor-skip-safari/`, creates a private Python environment there, runs a self-check, and registers a LaunchAgent so the program starts at login and restarts after a crash. It never launches Safari itself; it only becomes active while Safari is running.

### Required Safari settings (one-time)

1. **Show the Develop menu.** Open **Safari → Settings…** („Einstellungen…“, `⌘,`) and click **Advanced** („Erweitert“, the gear icon on the far right of the toolbar).
   *What you see:* a settings window with a row of icons at the top; the Advanced page lists several checkboxes. At the very bottom, tick **"Show features for web developers"** („Funktionen für Web-Entwickler anzeigen“). A new **Develop** menu („Entwickler“) now appears in the menu bar.
2. **Allow JavaScript from Apple Events.** Open the **Develop** menu and click **"Allow JavaScript from Apple Events"** („JavaScript von Apple-Events erlauben“).
   *What you see:* a dialog explaining that this lets other apps run JavaScript in Safari; confirm with your password or Touch ID. Afterwards the menu item has a checkmark.
3. **Allow the program to control Safari.** macOS may show a prompt like *"“python3” wants access to control “Safari”"* with **Don't Allow** / **Allow** („Nicht erlauben“ / „Erlauben“). Click **Allow**.
   *If you clicked "Don't Allow":* open **System Settings → Privacy & Security → Automation** („Datenschutz & Sicherheit → Automation“), expand the entry for `python3` and switch on **Safari**.

Then open a YouTube video with captions in Safari; the button appears while a sponsor read is playing.

> [!WARNING]
> **"Allow JavaScript from Apple Events" („JavaScript von Apple-Events erlauben“) is a global Safari setting.** While it is on, *every* program that you have granted Automation permission for Safari can run JavaScript in *any* open Safari tab, including pages where you are logged in, such as online banking or email.
> - Only grant Automation access to Safari to apps you trust.
> - Review the list under **System Settings → Privacy & Security → Automation**.
> - After uninstalling Sponsor Skip, **turn the setting off again**.

### Uninstall (Safari)

```bash
~/Library/Application\ Support/sponsor-skip-safari/app/safari/uninstall.sh
```

This stops the program and deletes the LaunchAgent, the install folder (including the cache), and the log folder `~/Library/Logs/sponsor-skip/`. Afterwards switch off "Allow JavaScript from Apple Events" (see warning above). Tabs that are already open keep the button until you reload them.

### Known limits (Safari)

- macOS + Safari desktop only; no iPhone/iPad.
- Requires the global developer setting described above.
- The program checks Safari every few seconds, so the button can appear ~1–3 s later than in Chrome, and up to ~15 s after a full page reload.
- No popup or on/off toggle. To pause it until the next login: `launchctl bootout gui/$(id -u)/io.github.kelianschulz.sponsor-skip.safari`; otherwise uninstall.
- Only `www.youtube.com` pages that Safari has loaded (background tabs work); private windows were not tested.
- Not signed or notarized: it is a script you run yourself, so feel free to read it first.
- **Upgrading from the first Safari version** (`tools/safari_companion.py --install-autostart`): run `./safari/install.sh` or `./safari/uninstall.sh` once, see [`docs/SAFARI.md`](docs/SAFARI.md#upgrading-from-the-v10-companion-pr-64).

Architecture, CLI flags, logs and troubleshooting: [`docs/SAFARI.md`](docs/SAFARI.md).

## Privacy

- **Local detection:** caption parsing and sponsor detection run on your device (in the Chrome extension, or in the background program on your Mac). No developer servers, no accounts, no analytics, no telemetry.
- **Network requests only to YouTube:** captions are read inside the YouTube page. Sponsor Skip first uses the captions the player already loaded, then YouTube's caption endpoints **without** cookies (`credentials: "omit"`). Only as a last fallback it uses YouTube's transcript endpoint (the request behind "Show transcript") **with** your YouTube cookies (`credentials: "include"`), which are sent to YouTube only.
- **Stored locally:**
  - Chrome: your on/off toggle and detected `{start, end}` timestamps for up to 200 videos in `chrome.storage.local`.
  - Safari: a cache (`~/Library/Application Support/sponsor-skip-safari/cache.sqlite3`, video IDs + timestamps) and logs in `~/Library/Logs/sponsor-skip/`, which list the video IDs you opened in Safari (no full URLs, no search queries, no captions).
  - Raw transcripts are never saved.
- Details: [Privacy Policy](https://kelianschulz.github.io/sponsor-skip/privacy-policy.html) (`docs/privacy-policy.html`).

## Known limitations (both variants)

- **Captions required:** videos without captions cannot be analyzed. Shorts and livestreams are skipped.
- **Not every sponsor is caught:** on independent test videos, roughly half of English and three quarters of German sponsor reads are detected cleanly; quieter or native-sounding reads can be missed.
- **Occasional boundary errors:** seamless transitions from a sponsor read into a related product discussion, or short reads right at `0:00`, can occasionally jump too far.
- **YouTube changes:** when YouTube changes its player or caption endpoints, caption loading can break until Sponsor Skip is updated.

## Licenses & attribution (non-commercial)

- **Source code:** [MIT License](LICENSE).
- **Training labels:** derived from [SponsorBlock](https://sponsor.ajay.app) data, licensed under [**CC BY-NC-SA 4.0**](https://creativecommons.org/licenses/by-nc-sa/4.0/) (Attribution, Non-Commercial, Share-Alike).
- **External caption dataset:** derived from [ScriptSmith/sponsorblock-youtube-metadata-2024](https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024), licensed under [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/) (Attribution).
- **Non-commercial distribution:** because the bundled models are derived from SponsorBlock labels, the models and the packaged extension and Safari program are strictly **non-commercial (CC BY-NC-SA 4.0)**, with attribution and share-alike.

---

**For developers:** [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) covers the architecture of both variants, the shared code, datasets, evaluation (`docs/results.png`), tests, and the build and release process.
