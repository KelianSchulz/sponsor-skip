# Privacy Policy — Sponsor Skip

*Last updated: 2026-12-20*

## Summary
**Sponsor Skip does not collect, store, transmit, or sell any personal data or browsing data.** Everything runs 100% locally in your Chrome browser.

## What the extension accesses and why
- **YouTube watch pages (`https://www.youtube.com/*`):** Sponsor Skip reads the captions/transcript of the YouTube video you are currently watching in order to detect sponsor segments and display the "Skip sponsor" button in the player.
- **Local browser storage (`chrome.storage.local`):** Sponsor Skip stores your on/off preference and a local cache of detected `{start, end}` timestamps (up to 200 recent videos) on your own device so the same video does not need to be re-analyzed on reload.
- **Active tab URL (`activeTab`):** Used only when you click the extension icon to open the popup, so the popup can display the detected segments for the current YouTube video.

## What Sponsor Skip does NOT do
- **No external servers:** The Store version makes zero network requests to any backend or third-party API.
- **No tracking or analytics:** No cookies, no telemetry, no crash reporting, no fingerprinting.
- **No data sharing:** No data is ever sold, transferred, or shared with third parties.

## Contact & Source Code
Sponsor Skip is an open-source, non-commercial project:  
[https://github.com/KelianSchulz/sponsor-skip](https://github.com/KelianSchulz/sponsor-skip)
