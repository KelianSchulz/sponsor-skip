# Sponsor Skip — Development, Architecture & Evaluation

Technical documentation for developers and reviewers. Current versions: **Chrome extension v1.0.0** (Chrome Web Store, models `ml-v9` / `ml-de-v8`) and **Safari for macOS v1.1.1** (background program). For installation and everyday use, see [README.md](../README.md) or the [project website](https://kelianschulz.github.io/sponsor-skip/).

## Contents

- [Repository layout](#repository-layout)
- [Chrome architecture (100% in-browser)](#chrome-architecture-100-in-browser)
- [Safari architecture (background program)](#safari-architecture-background-program)
- [Shared code between both variants](#shared-code-between-both-variants)
- [Caption sources and Android InnerTube fallback](#caption-sources-and-android-innertube-fallback)
- [Evolution from v1 to v9 (lessons learned)](#evolution-from-v1-to-v9-lessons-learned)
- [Datasets and split hygiene](#datasets-and-split-hygiene)
- [Final results (v9 on independent browser test sets)](#final-results-v9-on-independent-browser-test-sets)
- [Why recall matters less than overshoot here](#why-recall-matters-less-than-overshoot-here)
- [Tests](#tests)
- [Build and release](#build-and-release)
- [Known limitations (technical)](#known-limitations-technical)
- [Data sources and licenses](#data-sources-and-licenses)

## Repository layout

```text
sponsor-skip/
├── extension/            Chrome extension (Manifest V3, plain JS, no build step)
│   ├── manifest.json       v1.0.0; the Store build strips host_permissions
│   ├── page_bridge.js      MAIN world: caption sources, chapters, duration   (shared with Safari)
│   ├── transcript.js       track selection + caption parsers                 (shared with Safari)
│   ├── content.js/.css     "Skip sponsor · XX s" button, SPA navigation       (shared with Safari)
│   ├── background.js       service worker: loads models, detection, cache   (Chrome only)
│   ├── detector.js         JS detector: ml-v9, ml-de-v8, keyword-v8, HMM    (Chrome only)
│   ├── popup.*             toolbar popup                                     (Chrome only)
│   ├── models/             ml-v9.json, ml-de-v8.json                          (shared with Safari)
│   └── tests/              Node tests (parsers, detector, Python <-> JS parity)
├── safari/               Safari for macOS (background program, not an extension)
│   ├── sponsor_skip_safari.py  daemon: polls Safari, injects, detects, delivers (stdlib only)
│   ├── safari_bridge.jxa.js    one long-running osascript (JXA) process for Apple Events
│   ├── bridge_shim.js          in-page wrapper around the unmodified extension files
│   ├── install.sh / uninstall.sh / build_release.sh
│   ├── MANIFEST, VERSION       payload file list, Safari version (1.1.1)
│   └── tests/                  pytest + Node tests
├── backend/              Python: training, evaluation, reference detectors, json_store_detector.py
├── tools/                build_extension.js (Store ZIP), browser_test.js, collect_live_set.js
└── docs/                 website (index.html), privacy-policy.html, SAFARI.md, this file, results chart
```

## Chrome architecture (100% in-browser)

The Store build (`npm run build:store` → `dist/store/` and `dist/sponsor-skip-store.zip`, ~1.25 MB, v1.0.0) runs completely inside Chrome, without Python, `localhost`, or any external server:

```mermaid
flowchart LR
    PB["page_bridge.js (MAIN world)<br/>timedtext interception +<br/>innertube_android / get_transcript<br/>+ YouTube chapters"] -->|"captions & chapters"| CS["content.js<br/>Skip button UI +<br/>SPA / Shorts / live guards"]
    CS -->|"transcript"| SW["background.js (Service Worker)"]
    SW --> C{"chrome.storage.local<br/>cache (<= 200 videos)"}
    C -->|hit| SW
    C -->|miss| D["detector.js<br/>en: ml-v9.json (HMM)<br/>de: ml-de-v8.json (HMM)<br/>other: keyword-v8"]
    D --> C
```

- **Minimal permissions**: `storage` and `activeTab` only, content scripts scoped to `https://www.youtube.com/*`. The Store build sets `USE_LOCAL_BACKEND = false` and has no `host_permissions`.
- **Models** (`extension/models/`, ~3.7 MB uncompressed):
  - **English → `ml-v9`** (`ml-v9.json`, 70,808 features): two-stage compact refitted word/bigram TF-IDF + 8 bounded extra features (video position, gated `prox_after_intro`, `prox_before_cta`, `between_intro_and_cta`, sponsor chapter flag) + **2-state HMM Viterbi decoder** learned on English browser captions + structural safeguards (11.0 s post-CTA end cap, 4.5 s speech-pause/`[Music]` cut for sponsors starting before 30 s) + YouTube sponsor chapter boundaries.
  - **German → `ml-de-v8`** (`ml-de-v8.json`, 51,348 features): compact refitted TF-IDF trained on 134 browser-format German videos across 59 channels + 2-state HMM Viterbi decoder + sponsor chapter boundaries.
  - **Other languages → `keyword-v8`**: role-aware regex anchors (Intro / CTA / Weak) across adjacent caption lines + sponsor chapter boundaries.
- **Popup & cache**: on/off toggle, detected timestamps, detector badge, attributions; 200-video LRU cache in `chrome.storage.local` storing only `{method, language, segments: [{start, end}], cachedAt}`, never raw transcripts.

## Safari architecture (background program)

Safari has no Sponsor Skip extension. `safari/sponsor_skip_safari.py` runs as a per-user LaunchAgent and talks to Safari through Apple Events. Details, design decisions, CLI and troubleshooting: [`SAFARI.md`](SAFARI.md).

```text
LaunchAgent ──> sponsor_skip_safari.py (Python stdlib)
                  │  JSON lines over stdin/stdout
                  ▼
                osascript -l JavaScript safari_bridge.jxa.js   (one long-running process)
                  │  Apple Events: list tab URLs, "do JavaScript" in a tab
                  ▼
                Safari YouTube tab: bridge_shim.js + unmodified content.js / transcript.js / page_bridge.js
                  │  captions fetched inside the page (same origin, youtube.com only)
                  ▲  queued detection request ──> Python: json_store_detector.py ──> segments delivered back
```

- **Polling budget:** tab URLs every 3 s; a tab gets JavaScript checks every 1 s for 45 s after its URL changed; a 15 s sweep catches reloads; Safari closed → one `running()` check every 5 s, Safari is never launched. Measured: 0.43 % CPU for daemon + bridge with two YouTube tabs.
- **One injection per page:** guarded by `window.__SPONSOR_SKIP_SAFARI__`; every `do JavaScript` first checks that the tab still shows the expected URL.
- **No YouTube requests from Python:** the program has no network code; captions are fetched by the injected page code. `getSegments` is answered from the local cache only.
- **Local data:** SQLite cache `~/Library/Application Support/sponsor-skip-safari/cache.sqlite3` (video ID, method, segments, language), logs in `~/Library/Logs/sponsor-skip/` (`safari.log` with video IDs and statuses, never full URLs; `launchd.log`).

## Shared code between both variants

| Shared piece | Chrome | Safari |
|---|---|---|
| `extension/content.js`, `content.css` (button, SPA navigation) | content script | injected unchanged via `safari/bridge_shim.js` |
| `extension/transcript.js`, `page_bridge.js` (caption sources) | content script / MAIN world | injected unchanged via `safari/bridge_shim.js` |
| `extension/models/ml-v9.json`, `ml-de-v8.json` | loaded by `detector.js` | loaded by `backend/json_store_detector.py` |
| Detection logic | `extension/detector.js` | `backend/json_store_detector.py` (stdlib Python port) |

`bridge_shim.js` gives the extension files a small `chrome` object (`runtime.sendMessage`, `storage.local`) that queues requests for the Python program instead of a service worker; `window.chrome` itself is never set. Both detectors are kept identical by parity tests: `extension/tests/detector.test.js` compares `detector.js` with the Python reference (`backend/store_detector.py`), and `backend/tests/test_json_store_detector.py` compares `json_store_detector.py` with the same reference.

## Caption sources and Android InnerTube fallback

Reading captions reliably inside a YouTube watch page without flipping the user's CC setting is harder than it looks. `extension/page_bridge.js` tries three sources in order, strictly bound to the current `videoId`:

1. **Player `/api/timedtext` interception (`json3`)**: passively hooks YouTube's own `fetch`/`XHR` timedtext response whenever the player loads captions.
2. **Same-origin InnerTube `ANDROID` client (`innertube_android`, `srv3`)**: when captions are off, while pre-roll ads occupy the shared `<video>` element, or when YouTube's web timedtext request (`c=WEB`, `pot=…`) returns HTTP 200 with **0 bytes** (which happened in every unauthenticated Chromium test session without a BotGuard PO token), `page_bridge.js` sends a same-origin `POST /youtubei/v1/player` with `context.client = { clientName: "ANDROID", clientVersion: "20.10.38" }` and `credentials: "omit"`, then fetches the returned caption track URL.
3. **`/youtubei/v1/get_transcript` fallback**: last resort if the Android player call does not yield captions. This is the same request as YouTube's "Show transcript" panel and is sent with `credentials: "include"`, so the user's YouTube cookies go to youtube.com (and nowhere else). Sources 1 and 2 never send cookies of their own (`credentials: "omit"`).

**Honest note on the Android imitation:** yes, the extension presents itself as YouTube's Android client in the `/youtubei/v1/player` request body (the same technique used by `youtube-transcript-api` and `yt-dlp`). Without it, unauthenticated browser sessions received 0-byte `c=WEB` timedtext bodies and 400 errors on `get_transcript`, leaving the extension with no captions at all. This was kept deliberately as a pragmatic decision, with two known trade-offs: YouTube may enforce PO tokens on the Android client at any time without warning, and impersonating another client carries YouTube ToS and Chrome Web Store review risk.

**Track selection (`extension/transcript.js`)**: YouTube's Auto-Dub feature exposes multiple ASR tracks (e.g. `a.de` for the original German audio plus `a.en-US` for the English dub). Sponsor Skip selects the first/original ASR track rather than defaulting to `a.en`, and prefers a manual track only when it matches the video's spoken original language (avoiding translated manual subtitles).

## Evolution from v1 to v9 (lessons learned)

| Version | What changed | Key lesson learned |
|---|---|---|
| **v1** | Hard-coded timestamps in Chrome extension (`content.js`) | Proved non-intrusive player button UX and handling YouTube's SPA reuse of a single `<video>` element. |
| **v2** | Local FastAPI backend + SQLite cache; `keyword`, `ml` (TF-IDF + LR), `embed` (multilingual MiniLM) | Cross-lingual embeddings transferred EN → DE in principle, while TF-IDF needed language-matched training data. |
| **v3–v4** | Segment-level time-overlap & `IoU ≥ 0.5` evaluation (`evaluate.py`), `check_splits.py`, external ScriptSmith data | Snippet-level accuracy hides broken boundaries; evaluation must score seconds skipped and segment IoU on strictly disjoint splits. |
| **v5–v6** | Serverless browser port (`page_bridge.js`, `detector.js`, Store ZIP) + conservative boundaries (no post-CTA padding, 4 s duration cap, causal forward-only right-edge trimming, `p90` overshoot) | Symmetric ±2-snippet context smears sponsor probability past the ad end; causal right-edge trimming and duration capping cut overshoot dramatically. |
| **v7** | Live browser diagnosis (`1RsKsEpUH3c`) → original-ASR track fix, shared entity normalization (`caption_text.py`), two-line regex anchors, anchor boundary snapping (`anchor_boundaries.py`) | Real browser testing exposed two hidden distribution shifts: (1) **Auto-Dub tracks** (`a.en-US` picked on German videos), and (2) **undecoded `&nbsp;` entities** in 17% of ScriptSmith snippets, which caused `ml-v6` to learn 8,085 dead `"nbsp"` n-grams absent from real browser captions. |
| **v8** | **134 German browser-format training videos** (59 channels) + **2-state HMM with Viterbi decoding** + direct YouTube sponsor chapters + **two-stage compact vocabulary refit** | Matching the browser's exact caption format plus global HMM decoding transformed German (`live_test DE` hits **8.6% → 77.1%**, precision **0.93**, false alarms **26.9% → 5.9%**), and refitting on 100% of exported vocabulary fixed JS L2-norm drift for exact parity. However, an un-gated 150 s `prox_after_intro` feature kept English probabilities high past short ads (`live_test EN` `p90` jumped `4.02 s → 11.29 s`). |
| **v9 (`1.0.0`)** | **Fresh channel-disjoint English test set (`live_test_en2`, 30 videos / 30 unseen channels, 8 early `< 30 s`)**, 25 EN browser training videos, gated `prox_after_intro` (ends at CTA cluster or hand-back phrase), **EN browser-trained 2-state HMM**, structural 11 s post-CTA cap & 4.5 s early-sponsor pause guard | Inspecting v8 errors consumed the old `live_test` for English, so final measurement required a fresh channel-isolated test set held blind until model freeze. Gating `prox_after_intro` + EN browser HMM + structural guards cut EN false-alarm segments **5×** vs. v7 (**41.3% → 8.3%**), brought `p90` overshoot under 5 s (**4.35 s**), and reached **0.82** precision (`0.97` with `0` outliers on `< 30 s` pre-rolls). |

## Datasets and split hygiene

All splits are enforced automatically by `backend/check_splits.py` (which fails on any video ID appearing in two folders and verifies **zero channel overlap** between `eval/live_test_en2` and every other folder):

- **English training**: 78 own English videos (`data/videos`) + 2,306 normalized external ScriptSmith videos (`data/external/videos_en`) + 25 browser-format English videos (`data/browser_train/en`, 4× sample weight and source of the English HMM transition matrix).
- **German training**: 134 browser-format German videos across 59 channels (`data/browser_train/de`).
- **Calibration / validation (never evaluated as final test)**: `de_calib` (25 DE), `live_calib` (24 browser videos: 12 EN / 12 DE), plus held-out validation splits of `data/videos` (`EN_val`, 12) and `browser_train/*`.
- **Final independent test sets**:
  - **`live_test_en2` (30 EN, 34 sponsor segments, 8 early `< 30 s`)**: 30 browser-collected English videos from 30 channels that appear in no other folder; kept completely blind until `ml-v9` was frozen.
  - **`live_test DE` (24 DE, 35 sponsor segments)**: 24 independent browser-collected German videos across unseen channels.
  - *(Note: the 24 English videos of the older `live_test` set were used to diagnose v8's overshoot bug and are therefore reported only as a non-independent control check.)*

Raw transcripts and video JSONs are gitignored; only `video_ids.txt` ID lists are committed.

## Final results (v9 on independent browser test sets)

Measured once with `backend/evaluate_v9_final.py` on the independent browser-format test sets (`live_test_en2` for English, `live_test DE` for German), comparing shipped Store **v7**, **v8**, and **v9 (`1.0.0`)** at the segment level (seconds, pooled):

| Set | Version | Videos | P (pooled) | R (pooled) | F1 (pooled) | Hits (IoU ≥ 0.5) | Overshoot mean / p90 / max (s) | > 10 s | False alarms (total: before / after) |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| **live_test_en2 (EN, new)** | v7 (`ml-v7`) | 30 | 0.60 | 0.62 | 0.61 | 52.9% (18/34) | 1.97 / 7.80 / 24.90 | 2 | 41.3% (15.9% / 25.4%) |
| **live_test_en2 (EN, new)** | v8 (`ml-v8`) | 30 | 0.77 | 0.64 | 0.70 | 52.9% (18/34) | 3.76 / 3.52 / 62.96 | 2 | 25.6% (20.5% / 5.1%) |
| **live_test_en2 (EN, new)** | **v9 (`ml-v9`)** | 30 | **0.82** | 0.59 | 0.68 | 47.1% (16/34) | 4.22 / **4.35** / 63.96 | **1** | **8.3%** (8.3% / **0.0%**) |
| *subset: early < 30 s (EN)* | v7 (`ml-v7`) | 8 | 0.91 | 0.79 | 0.85 | 72.7% (8/11) | 1.21 / 2.78 / 9.79 | 0 | 8.3% (0.0% / 8.3%) |
| *subset: early < 30 s (EN)* | v8 (`ml-v8`) | 8 | 0.93 | 0.84 | 0.89 | 72.7% (8/11) | 1.07 / 3.51 / 3.57 | 0 | 9.1% (9.1% / 0.0%) |
| *subset: early < 30 s (EN)* | **v9 (`ml-v9`)** | 8 | **0.97** | 0.72 | 0.83 | 63.6% (7/11) | **0.96 / 2.59** / 4.57 | **0** | **0.0%** (0.0% / 0.0%) |
| **live_test DE (independent)** | v7 (`keyword-v7`) | 24 | 0.69 | 0.18 | 0.29 | 8.6% (3/35) | 0.01 / 0.00 / 0.20 | 0 | 26.9% (7.7% / 19.2%) |
| **live_test DE (independent)** | **v8/v9 (`ml-de-v8`)** | 24 | **0.93** | **0.67** | **0.78** | **77.1% (27/35)** | 1.91 / 6.99 / 19.39 | 1 | **5.9%** (2.9% / 2.9%) |
| **Combined independent (EN2 + DE)** | v7 Store | 54 | 0.62 | 0.40 | 0.48 | 30.4% (21/69) | 1.31 / 2.75 / 24.90 | 2 | 37.1% (13.5% / 23.6%) |
| **Combined independent (EN2 + DE)** | v8 Store | 54 | 0.84 | 0.66 | 0.74 | 65.2% (45/69) | 2.79 / 6.74 / 62.96 | 3 | 16.4% (12.3% / 4.1%) |
| **Combined independent (EN2 + DE)** | **v9 Store (`1.0.0`)** | 54 | **0.87** | 0.63 | 0.73 | 62.3% (43/69) | 2.85 / 6.93 / 63.96 | **2** | **6.9%** (5.2% / **1.7%**) |

![Sponsor Skip Store v1.0.0 / v9 results](results.png)

*Pooled segment-level precision, recall, and IoU ≥ 0.5 hit share on the independent browser test sets (`live_test_en2` and `live_test DE`), generated from `docs/results.json` by `backend/plot_results.py`.*

*(Control check on the older 24-video `live_test EN` set—no longer independent for English: `ml-v9` reduced `p90` overshoot from `11.29 s → 5.95 s`, `> 10 s` outliers from `3 → 1`, and false alarms from `30.3% → 19.2%`, while keeping `F1 = 0.70` and trading hits `56.7% → 50.0%`.)*

## Why recall matters less than overshoot here

Early versions (v3–v4) optimized primarily for recall under the assumption that a non-auto-skipping button makes false alarms cheap. Real browser usage across v5–v9 showed that **overshoot (jumping past the end of a sponsor read into real video content) and frequent false-alarm buttons hurt the user experience far more than imperfect recall**:

- **Missing an ad or ending 1–2 s early is low-cost**: if a sponsor read is missed, the button simply does not appear and the user scrubs manually; if a skip lands 2 seconds before the ad ends, the user hears the last phrase of the tagline and continues watching uninterrupted.
- **Overshooting breaks trust immediately**: clicking "Skip sponsor" and landing 15–40 seconds into the main video makes the viewer miss actual content without realizing it, forcing them to rewind and hunt for where the host resumed. Once that happens twice, users stop clicking the button altogether.
- **False-alarm fatigue**: showing a skip button on 30–40% of normal content segments makes the UI noisy and unreliable.

That asymmetry drove the v9 design: gating `prox_after_intro` at CTAs and transition phrases, decoding both English and German with 2-state HMM Viterbi sequences, and adding structural post-CTA and pre-roll pause caps. On English `live_test_en2`, v9 deliberately trades ~6 percentage points of hit rate (`52.9% → 47.1%`) to bring `p90` overshoot down to `4.35 s`, cut false-alarm segments fivefold (`41.3% → 8.3%`, `0.0%` completely after the ad), and raise precision to `0.82` (`0.93` on German).

## Tests

Requirements: Node.js 20+, Python 3 for the backend (project venv in `backend/.venv`), Python ≥ 3.9 standard library for the Safari program.

```bash
cd backend
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # once
.venv/bin/python -m pytest                # backend tests + ../safari/tests (see pytest.ini testpaths); no network
.venv/bin/python check_splits.py          # zero video overlap + live_test_en2 channel isolation
cd ..
npm run test:extension                    # Node: caption parsers, detector rules, Python <-> JS parity
npm run test:safari                       # Node: Safari bridge shim (node --test safari/tests/)
```

What the Safari tests cover: polling and injection logic with a fake bridge (one injection per page, SPA navigation, reloads, closed tabs, permission errors, page-data validation, log privacy), the real JXA bridge process protocol with a fake `osascript`, `--check` with Apple's `/usr/bin/python3` 3.9, and `install.sh` / `uninstall.sh` / `build_release.sh` in a temporary HOME with a fake `launchctl` (including "HOME is empty after uninstall").

Optional live browser test against YouTube (Playwright Chromium, at most 5 videos, ≥ 20 s pause, stops on 429/Captcha):

```bash
node tools/browser_test.js --extension dist/store --no-backend --pause 23 --videos Wtg_dseSNeU,KoJ0Pih0Ssc,4hn9dT5q-O8
```

## Build and release

**Chrome (Store package)**

```bash
npm run build:store     # dist/store/ + dist/sponsor-skip-store.zip
```

`tools/build_extension.js` copies `extension/` without `tests/`, strips `host_permissions` and sets `USE_LOCAL_BACKEND = false`. The ZIP is uploaded manually in the Chrome Web Store Developer Dashboard. Changes to the Safari variant or the docs do not change this package; check by comparing the SHA-256 of every file in `dist/store/` before and after.

**Safari (GitHub release)**

```bash
./safari/build_release.sh   # dist/sponsor-skip-safari-<VERSION>.zip, VERSION from safari/VERSION
```

The ZIP contains a folder `sponsor-skip-safari-<VERSION>/` with every file listed in `safari/MANIFEST` at its repo-relative path, plus `LICENSE` and `README-SAFARI.txt`. Release steps:

1. Bump `safari/VERSION`, update version mentions in `README.md`, `docs/index.html`, `docs/SAFARI.md`.
2. Merge the PR (tests green), then tag the merge commit on `main`: `gh release create v<VERSION> dist/sponsor-skip-safari-<VERSION>.zip --target main`, built from exactly that commit.
3. Mark older Safari releases as superseded; leave the Chrome release `v1.0.0` (Store ZIP) untouched.

**Safari program for development**

```bash
python3 safari/sponsor_skip_safari.py --check             # models, EN/DE self-test, bundle, Safari connection
python3 safari/sponsor_skip_safari.py --check --no-safari # without touching Safari
python3 safari/sponsor_skip_safari.py                     # run in the foreground (logs to the terminal too)
```

Committed models live in `backend/models/` (`ml-v9.joblib`, `ml-de-v8.joblib`) and `extension/models/` (`ml-v9.json`, `ml-de-v8.json`).

## Known limitations (technical)

- **Two remaining `> 10 s` overshoot outliers (out of 54 independent test videos)**:
  - **`tjFQO20LecM`** (EN, `live_test_en2`, `+64.0 s`: detected `161.8–273.4 s` vs. SponsorBlock `169.2–209.4 s`) — the video transitions seamlessly from the paid read into an extended discussion of closely related hardware without a matched CTA anchor or hand-back phrase.
  - **`FS4EEByueqY`** (DE, `live_test DE`, `+19.4 s`: detected `6.4–35.4 s` vs. SponsorBlock `0.0–16.0 s`) — a short 16 s opening sponsor right at `t = 0` that blends directly into the host's opening moderation.
- **German `p90` overshoot (`6.99 s`)**: while 23 of 24 German test videos stay `≤ 10 s` (`mean = 1.91 s`, `77.1%` hits, `0.93` precision, `5.9%` false alarms), `p90` on `live_test DE` sits at `6.99 s` (~2 s above the 5 s target).
- **Test-set sample size (`30 EN` / `24 DE` videos)**: independent browser metrics rest on 54 videos (69 sponsor segments), so a single video shifts rates by ~3–4 percentage points.
- **Android InnerTube dependency (`innertube_android`)**: reliable caption access when CC is off or `c=WEB` returns 0 bytes currently depends on `clientName: "ANDROID"` requests to `/youtubei/v1/player`. YouTube can break this path at any time by requiring PO tokens for Android clients, and client impersonation carries YouTube ToS and Chrome Web Store review risk.
- **Caption & format scope**: requires YouTube captions (ASR or manual); YouTube Shorts and livestreams are skipped automatically; English and German have dedicated ML + HMM models while other languages fall back to `keyword-v8`.

## Data sources and licenses

- **Code**: [MIT](../LICENSE).
- **SponsorBlock labels**: [SponsorBlock](https://sponsor.ajay.app) data is licensed under [**CC BY-NC-SA 4.0**](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **External transcripts & metadata**: [ScriptSmith/sponsorblock-youtube-metadata-2024](https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024) is licensed under [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/).
- **Consequence for derived artifacts**: because the committed ID lists and trained classifiers (`backend/models/ml-v9.joblib`, `backend/models/ml-de-v8.joblib`, `extension/models/ml-v9.json`, `extension/models/ml-de-v8.json`, and the packaged `dist/sponsor-skip-store.zip`) are derived from SponsorBlock data, they are subject to **CC BY-NC-SA 4.0**: **non-commercial use only (NC)**, **attribution required (BY)**, and **share-alike under the same license (SA)**.
- **Transcripts**: belong to their respective video owners, are gitignored, and are never redistributed in this repository.
