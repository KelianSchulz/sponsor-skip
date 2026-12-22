# Sponsor Skip — Development, Architecture & Evaluation (v9 / v1.0.0)

Technical documentation for developers and reviewers. For installation and everyday usage, see [README.md](../README.md) or the [project website](https://kelianschulz.github.io/sponsor-skip/).

## Contents

- [Store architecture (100% in-browser)](#store-architecture-100-in-browser)
- [Caption sources and Android InnerTube fallback](#caption-sources-and-android-innertube-fallback)
- [Evolution from v1 to v9 (lessons learned)](#evolution-from-v1-to-v9-lessons-learned)
- [Datasets and split hygiene](#datasets-and-split-hygiene)
- [Final results (v9 on independent browser test sets)](#final-results-v9-on-independent-browser-test-sets)
- [Why recall matters less than overshoot here](#why-recall-matters-less-than-overshoot-here)
- [Setup, building, and testing locally](#setup-building-and-testing-locally)
- [Known limitations (technical)](#known-limitations-technical)
- [Data sources and licenses](#data-sources-and-licenses)

## Store architecture (100% in-browser)

The Store build (`npm run build:store` → `dist/store/` and `dist/sponsor-skip-store.zip`, **1.25 MB**, v1.0.0) runs completely inside Chrome without Python, without `localhost`, and without any external server:

```mermaid
flowchart LR
    PB["page_bridge.js (MAIN world)<br/>timedtext interception +<br/>innertube_android / get_transcript<br/>+ YouTube chapters"] -->|"captions & chapters"| CS["content.js<br/>Skip button UI +<br/>SPA / Shorts / live guards"]
    CS -->|"transcript"| SW["background.js (Service Worker)"]
    SW --> C{"chrome.storage.local<br/>cache (<= 200 videos)"}
    C -->|hit| SW
    C -->|miss| D["detector.js (3.74 MB total)<br/>en: ml-v9.json (2.14 MB, HMM)<br/>de: ml-de-v8.json (1.59 MB, HMM)<br/>other: keyword-v8"]
    D --> C
```

- **Minimal permissions**: `storage` and `activeTab` only, with content scripts scoped to `https://www.youtube.com/*` (`USE_LOCAL_BACKEND = false`, zero `host_permissions` in the Store package).
- **In-browser models (`3.74 MB` uncompressed total, well under 10 MB)**:
  - **English (`en`) → `ml-v9`** (`extension/models/ml-v9.json`, **2.14 MB**, 70,808 features): two-stage compact refitted word/bigram TF-IDF + 8 bounded extra features (video position, gated `prox_after_intro` that turns off after a CTA cluster or hand-back transition phrase, `prox_before_cta`, `between_intro_and_cta`, sponsor chapter flag) + **2-state HMM Viterbi decoder** learned on English browser captions + structural safeguards (**11.0 s** post-CTA end cap, **4.5 s** speech-pause/`[Music]` cut for video-start `< 30 s` ads) + direct YouTube sponsor chapter boundaries.
  - **German (`de`) → `ml-de-v8`** (`extension/models/ml-de-v8.json`, **1.59 MB**, 51,348 features): compact refitted TF-IDF trained on 134 browser-format German videos across 59 channels + **2-state HMM Viterbi decoder** + direct YouTube sponsor chapter boundaries.
  - **Other languages → `keyword-v8`**: role-aware regex anchors (Intro / CTA / Weak) matched across adjacent caption lines + direct sponsor chapter boundaries.
- **Exact Python ↔ JS parity**: because both models are refitted on 100% of their exported vocabulary with 5/6-decimal rounded IDF and classifier weights (no post-hoc pruning), Python (`backend/store_detector.py`) and JavaScript (`extension/detector.js`) compute identical L2 norms, probabilities, Viterbi paths, and segment boundaries (**104/104 exact segment matches** across all live browser datasets, continuously enforced by `extension/tests/detector.test.js`).
- **Popup & local cache (`extension/popup.html`, `extension/background.js`)**: on/off toggle, detected timestamps and active detector badge for the current tab, data-source attributions, and a 200-video LRU cache in `chrome.storage.local` (storing only `{method, language, segments: [{start, end}], cachedAt}`—never raw transcripts).

| Path | Responsibility |
|---|---|
| `extension/manifest.json` | Manifest V3 definition (`v1.0.0`); `tools/build_extension.js` strips `host_permissions` for Store |
| `extension/page_bridge.js` | MAIN-world script: caption interception, `innertube_android` & `get_transcript` fallbacks, chapters & duration per `videoId` |
| `extension/transcript.js` | Track selection (original spoken language / Auto-Dub guard) and `json3` / `srv3` / `srv1` / `get_transcript` parsers |
| `extension/detector.js` | Full JS port of `ml-v9`, `ml-de-v8`, `keyword-v8`, HMM Viterbi, gated extra features, CTA/early guards, and chapter boundaries |
| `extension/background.js` | Service worker: loads JSON models, runs local detection (or optional dev backend), caches in `chrome.storage.local` |
| `extension/content.js`, `content.css` | Player button UI (`Skip sponsor · XX s`), SPA navigation tracking, Shorts/livestream guards |
| `extension/popup.html`, `popup.js` | Extension popup: toggle, detected segment list, active detector badge, license attributions |
| `tools/build_extension.js` | Packages `dist/store/` and `dist/sponsor-skip-store.zip` (`npm run build:store`) |
| `safari/sponsor_skip_safari.py` | macOS Safari companion daemon (stdlib only): polls Safari tabs, injects the bundle, runs `json_store_detector.py`, SQLite cache; started by a LaunchAgent |
| `safari/safari_bridge.jxa.js` | One long-running `osascript -l JavaScript` process that talks to Safari via Apple Events (JSON lines on stdin) |
| `safari/bridge_shim.js` | In-page shim wrapping the unmodified `content.js`, `transcript.js`, `page_bridge.js`, `content.css` for Safari YouTube tabs |
| `safari/install.sh`, `uninstall.sh`, `build_release.sh`, `MANIFEST`, `VERSION` | Per-user install/uninstall (no sudo), release ZIP build, payload file list, companion version (`1.1.0`) |
| `tools/browser_test.js` | Headed Playwright Chromium end-to-end test (captions, local detection, button click, seek) |
| `tools/collect_live_set.js` | Collects browser-format caption datasets + SponsorBlock categories + YouTube chapters (strict rate limits) |
| `backend/json_store_detector.py` | Pure-stdlib Python JSON model detector (`ml-v9.json`, `ml-de-v8.json`, `keyword-v8`) with exact parity for stock macOS `/usr/bin/python3` |
| `backend/store_detector.py`, `ml_detector.py`, `hmm_decoder.py`, `extra_features.py`, `anchor_boundaries.py`, `chapter_detector.py`, `keyword_detector.py` | Python reference detectors, feature extraction, HMM decoder, and structural boundary guards |
| `backend/train_v8_models.py`, `train_v9_en_model.py`, `export_ml_json.py` | Model training and exact-parity JSON export |
| `backend/check_splits.py` | Leakage guard: zero video overlap across all roles + zero channel overlap for `eval/live_test_en2` |
| `backend/evaluate.py`, `evaluate_v9_final.py`, `plot_results.py` | Segment-level evaluation (P, R, F1, IoU ≥ 0.5 hits, overshoot percentiles, outside shares) and chart generation |
| `docs/SAFARI.md` | Safari companion architecture, design decisions, polling budget, CLI reference, troubleshooting, and release build |
| `docs/index.html`, `docs/privacy-policy.html` | Static GitHub Pages landing page (`https://kelianschulz.github.io/sponsor-skip/`) and privacy policy |

## Caption sources and Android InnerTube fallback

Reading captions reliably inside a YouTube watch page without flipping the user's CC setting is harder than it looks. `extension/page_bridge.js` tries three sources in order, strictly bound to the current `videoId`:

1. **Player `/api/timedtext` interception (`json3`)**: passively hooks YouTube's own `fetch`/`XHR` timedtext response whenever the player loads captions.
2. **Same-origin InnerTube `ANDROID` client (`innertube_android`, `srv3`)**: when captions are off, while pre-roll ads occupy the shared `<video>` element, or when YouTube's web timedtext request (`c=WEB`, `pot=…`) returns HTTP 200 with **0 bytes** (which happened in every unauthenticated Chromium test session without a BotGuard PO token), `page_bridge.js` sends a same-origin `POST /youtubei/v1/player` with `context.client = { clientName: "ANDROID", clientVersion: "20.10.38" }` and `credentials: "omit"`, then fetches the returned caption track URL.
3. **`/youtubei/v1/get_transcript` fallback**: last resort if the Android player call does not yield captions.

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

## Setup, building, and testing locally

Requirements: Node.js 20+ (for extension tests and Store packaging), Python 3 (tested with 3.15, for backend/training/evaluation; the Safari companion needs only Python >= 3.9 stdlib), Google Chrome (and Safari on macOS for the companion).

**Build and test the extension**

```bash
npm install                               # Playwright devDependency for browser_test.js (optional for build)
npm run build:store                       # outputs dist/store/ and dist/sponsor-skip-store.zip (1.25 MB, v1.0.0)
npm run test:extension                    # Node tests (caption parsers, detector rules, Python <-> JS parity)
npm run test:safari                       # Node tests for the Safari bridge shim (node --test safari/tests/)
```

**Safari companion (macOS)**

```bash
python3 safari/sponsor_skip_safari.py --check             # self-check: models, EN/DE detector, bundle build, Safari Apple Events
python3 safari/sponsor_skip_safari.py --check --no-safari # same without touching Safari
./safari/build_release.sh                                 # builds sponsor-skip-safari-<VERSION>.zip from safari/MANIFEST
```

See [`SAFARI.md`](SAFARI.md) for all flags and the architecture.

**Python backend, tests, and offline evaluation**

Committed models live in `backend/models/` (`ml-v9.joblib`, `ml-de-v8.joblib`) and `extension/models/` (`ml-v9.json`, `ml-de-v8.json`). Unused legacy models (`embed-v7.joblib`, `ml-v8.*`) have been removed.

```bash
cd backend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest                # Python unit tests incl. ../safari/tests (pytest.ini testpaths), no network needed
.venv/bin/python check_splits.py          # verifies zero video overlap + live_test_en2 channel isolation
.venv/bin/python plot_results.py ../docs/results.json ../docs/results.png
```

Optional live browser test against YouTube (uses Playwright Chromium, capped at 5 videos with ≥20 s pause and immediate abort on 429/Captcha):

```bash
node tools/browser_test.js --extension dist/store --no-backend --pause 23 --videos Wtg_dseSNeU,KoJ0Pih0Ssc,4hn9dT5q-O8
```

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
