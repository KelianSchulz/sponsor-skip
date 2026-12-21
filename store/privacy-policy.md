# Privacy Policy — Sponsor Skip

*Last updated: 2026-12-21 (v1.0.0)*  
*Public GitHub Pages URL:* `https://kelianschulz.github.io/sponsor-skip/privacy-policy.html` (source: `docs/privacy-policy.html`)

## Summary
**Sponsor Skip does not collect, store, transmit, or sell any personal data or browsing data.** All sponsor detection runs 100% locally inside your Chrome browser.

## What the extension accesses and why
- **YouTube watch pages (`https://www.youtube.com/*` content scripts):** Sponsor Skip reads the captions and chapter markers of the YouTube video you are currently watching—either from the YouTube player's own caption response or via a same-origin YouTube player/caption request without cookies (`credentials: "omit"`) when captions are turned off—solely in memory inside your browser to detect sponsor timestamps and show the "Skip sponsor" button in the player.
- **Local browser storage (`storage` / `chrome.storage.local`):** Sponsor Skip stores only your on/off preference (`enabled`) and a local cache of detected `{start, end}` timestamps, language code, and detector name for up to 200 recent videos on your device so reloads do not re-analyze the same video. Raw transcripts are never saved to storage.
- **Active tab URL (`activeTab`):** Used only when you click the extension icon to open the popup, so the popup can display the detected sponsor segments for the currently open YouTube video.

## What Sponsor Skip does NOT do
- **No external or developer servers:** The Store version makes zero network requests to any developer backend or third-party service. All models (`ml-v9.json`, `ml-de-v8.json`) are bundled inside the extension.
- **No tracking or analytics:** No cookies, no telemetry, no crash reporting, no fingerprinting.
- **No data sharing:** No video IDs, transcripts, or browsing history ever leave your browser, and no data is sold, transferred, or shared with third parties.

## Contact & Source Code
Sponsor Skip is an open-source, non-commercial project:  
[https://github.com/KelianSchulz/sponsor-skip](https://github.com/KelianSchulz/sponsor-skip)
