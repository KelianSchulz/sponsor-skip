# Chrome Web Store Developer Dashboard — Form Answers

Use these pre-filled answers when submitting `dist/sponsor-skip-store.zip` in the Chrome Web Store Developer Dashboard.

## 1. Store Listing
- **Name:** `Sponsor Skip`
- **Summary (Short description):** See `store/listing.md` (129 chars).
- **Description:** See `store/listing.md` (English or German).
- **Category:** `Productivity` (or `Tools`)
- **Language:** `English` (with German description option if localized)
- **Pricing & Distribution:** `Free` (required: non-commercial CC BY-NC-SA 4.0 license).

## 2. Privacy Practices Tab

### Single Purpose Description
> Detects paid sponsor segments locally from YouTube video captions and displays an optional "Skip sponsor" button in the YouTube player.

### Permission Justifications
- **`storage`:**
  > Stores the user's extension on/off toggle and a local cache of detected sponsor `{start, end}` timestamps (up to 200 recent videos) in `chrome.storage.local` so videos are not re-analyzed on reload. No data leaves the browser.
- **`activeTab`:**
  > Reads the active tab's YouTube URL only when the user clicks the extension icon to open the popup, so the popup can display the detected sponsor segments for the currently open video.
- **Host access (`https://www.youtube.com/*` content script):**
  > Runs on YouTube watch pages to read the video's caption track, detect sponsor segments locally in the browser, and render the "Skip sponsor" button inside `#movie_player`.

### Remote Code
- **Are you using remote code?** → **No, I am not using Remote code.**
  *(All JavaScript and the `ml-v7.json` model weights are bundled inside `dist/sponsor-skip-store.zip`.)*

### Data Usage Disclosures
- **Does your extension collect or use user data?** → **No** (leave all data-collection checkboxes unchecked: no PII, no browsing history transmitted, no web activity collected).
- **Privacy Policy URL:** Host `store/privacy-policy.html` (e.g., via GitHub Pages or raw/docs URL) and paste that public URL here.
- **Certify compliance:** Check all three Developer Program Policies certifications (does not sell data, etc.).
