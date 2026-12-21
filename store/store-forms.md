# Chrome Web Store Developer Dashboard — Form Answers (v1.0.0)

Use these pre-filled answers when submitting `dist/sponsor-skip-store.zip` (`v1.0.0`, ~1.25 MB) in the Chrome Web Store Developer Dashboard.

## 1. Store Listing
- **Name:** `Sponsor Skip`
- **Version:** `1.0.0`
- **Summary (Short description):** See `store/listing.md` (129 chars).
- **Description:** See `store/listing.md` (English and German).
- **Category:** `Productivity` (or `Tools`)
- **Language:** `English` (with German description option if localized)
- **Pricing & Distribution:** `Free` (required: non-commercial CC BY-NC-SA 4.0 license).

## 2. Privacy Practices Tab

### Single Purpose Description
> Detects paid sponsor segments locally from YouTube video captions and displays an optional "Skip sponsor" button in the YouTube player.

### Permission Justifications
*(Note: The Store build produced by `npm run build:store` strips `host_permissions` completely—there is no `localhost` or broad host permission in `dist/sponsor-skip-store.zip`.)*

- **`storage`:**
  > Stores only the user's extension on/off toggle (`enabled`) and a local LRU cache of detected sponsor `{start, end}` timestamps, language code, and detector name (up to 200 recent videos) in `chrome.storage.local` so videos are not re-analyzed on reload. Raw captions/transcripts are never persisted to storage, and no data leaves the browser.
- **`activeTab`:**
  > Reads the active tab's YouTube URL only when the user clicks the extension icon to open the popup, so the popup can display the detected sponsor segments for the currently open video.
- **Content scripts on `https://www.youtube.com/*` (`transcript.js`, `content.js`, `content.css`, and MAIN-world `page_bridge.js`):**
  > Runs exclusively on YouTube pages to read the active watch page's caption track and chapter markers (from the player's own timedtext response or a same-origin YouTube player/caption request with `credentials: "omit"` when captions are turned off), pass the transcript in memory to the local extension service worker for sponsor detection, and render the optional "Skip sponsor" button inside `#movie_player`.

### Remote Code
- **Are you using remote code?** → **No, I am not using Remote code.**
  *(All JavaScript—including `detector.js`—and both bundled models `models/ml-v9.json` [2.14 MB, English] and `models/ml-de-v8.json` [1.59 MB, German] are packaged statically inside `dist/sponsor-skip-store.zip`. Zero code or model weights are fetched at runtime.)*

### Data Usage Disclosures
- **Does your extension collect or use user data?** → **No**
  *(Leave all Chrome Web Store user-data collection checkboxes unchecked: no PII, no health/financial/auth data, no personal communications, no location, no web history or user activity collected or transmitted off-device. All caption analysis happens transiently in browser memory; only `{start, end}` timestamps for up to 200 recent videos remain locally in `chrome.storage.local`.)*
- **Privacy Policy URL:** `https://kelianschulz.github.io/sponsor-skip/privacy-policy.html`
  *(Served via GitHub Pages from `docs/privacy-policy.html`; enable GitHub Pages on branch `main`, folder `/docs` in repository Settings → Pages.)*
- **Certify compliance:** Check all three Developer Program Policies certifications (does not sell data, etc.).
