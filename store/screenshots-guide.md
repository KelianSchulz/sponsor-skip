# Screenshot Guide for Chrome Web Store (1280×800)

The Chrome Web Store requires at least 1 screenshot (recommended 2–3) at **1280×800** (or 640×400), PNG or JPEG (no alpha). Do **not** commit screenshots containing third-party YouTube thumbnails to the public GitHub repo.

## Recommended Screenshots

1. **In-player "Skip sponsor" button (1280×800)**
   - Load `dist/store/` unpacked in Chrome (`chrome://extensions` → Developer mode → Load unpacked).
   - Open a Creative Commons / own test video (or crop/blur third-party recommendations in the sidebar) and seek to a detected sponsor segment so the **"Skip sponsor"** button with its countdown is clearly visible in the bottom-right of the player.
   - Resize the browser window or capture the viewport at `1280×800` (DevTools → Device Toolbar → Custom `1280×800` → Capture screenshot).

2. **Extension Popup showing detected segments (1280×800)**
   - On the same watch page, click the **Sponsor Skip** icon in the Chrome toolbar so the popup opens, showing the toggle ON, the detected `MM:SS – MM:SS` segments, and the `ml-v9` / `ml-de-v8` / `keyword-v8` detector badge.
   - Capture at `1280×800` (or place the popup screenshot centered on a clean `#0f172a` / `#f8fafc` canvas at `1280×800`).

3. **Store Icon / Promo Tile (optional, 440×280 small promo tile)**
   - Use `extension/icons/icon128.png` centered on a `#0f172a` background with the title "Sponsor Skip" and subtitle "Local AI sponsor detection for YouTube".
