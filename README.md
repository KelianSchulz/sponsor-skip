# Sponsor Skip

A Chrome extension that shows a **"Skip sponsor"** button on YouTube videos. Sponsor segments are **detected automatically from the video transcript** by a local Python backend.

> **Status:** Completed learning and portfolio project. All planned versions (v1–v4) are finished: Chrome extension, FastAPI backend with SQLite caching, three detectors (`keyword-v4`, `ml-v4`, `embed-v4`), language-aware `method=auto`, and segment-level evaluation on English and German test sets.

## Contents

- [What it does and why](#what-it-does-and-why)
- [Architecture](#architecture)
- [Store version (serverless browser architecture)](#store-version-serverless-browser-architecture)
- [Setup and running locally](#setup-and-running-locally)
- [The three detectors and `method=auto`](#the-three-detectors-and-methodauto)
- [Dataset and splits](#dataset-and-splits)
- [Results (v3 vs. v4)](#results-v3-vs-v4)
- [Why recall matters more than precision here](#why-recall-matters-more-than-precision-here)
- [Cross-lingual transfer](#cross-lingual-transfer)
- [Error analysis](#error-analysis)
- [Known limitations](#known-limitations)
- [Data sources and licenses](#data-sources-and-licenses)
- [Future work](#future-work)

## What it does and why

While a sponsor segment is playing, a **"Skip sponsor"** button appears in the YouTube player. One click jumps to the end of the segment.

[SponsorBlock](https://sponsor.ajay.app) already does this very well, but it is **crowdsourced**: someone has to watch the video and submit the segment first. Brand-new videos or videos from smaller channels often have no segments yet.

Sponsor Skip takes the opposite approach: the backend reads the video's **transcript** and detects sponsor segments automatically, so it works on any video with captions. SponsorBlock is used only as a source of **training labels** and as the **ground-truth reference** for evaluation.

I built this project to learn agentic programming and code review—every merged change was reviewed and tested.

## Architecture

```mermaid
flowchart LR
    CS["Content script<br/>(youtube.com)"] -->|"message: getSegments"| SW["Service worker<br/>(background.js)"]
    SW -->|"GET /segments/{id}?method=auto"| API["FastAPI<br/>main.py"]
    API --> C{"SQLite cache<br/>(video_id, method)"}
    C -->|hit| API
    C -->|miss| T["Transcript<br/>youtube-transcript-api"]
    T --> D["Detector<br/>keyword | ml | embed"]
    D -->|"store, incl. empty result"| C
```

- **Content script** (`extension/content.js`, `extension/content.css`): monitors playback time, shows or hides the skip button, and jumps to the segment end on click. Because YouTube is a single-page app that reuses the same `<video>` element across navigations, it tracks which video the loaded segments belong to.
- **Service worker** (`extension/background.js`): the only part that talks to `localhost:8000` (content scripts run in `youtube.com`'s origin and are blocked from calling `localhost` directly; the service worker uses `host_permissions`).
- **Backend** (`backend/main.py`): `GET /segments/{video_id}?method=keyword|ml|embed|auto` returns `[{start, end}, …]` in seconds.
- **Cache** (`backend/cache.py`): SQLite cache keyed by `(video_id, method)` where `method` includes the detector version (`keyword-v4`, `ml-v4`, `embed-v4`). Empty results ("no sponsor found") are cached too; missing transcripts (`404`) and YouTube rate-limit blocks (`503`) are not. A separate `video_languages` table caches the transcript language per `video_id` so `method=auto` only fetches the transcript once.

| File | Responsibility |
|---|---|
| `extension/manifest.json` | Manifest V3 extension definition |
| `extension/content.js`, `content.css` | Skip button UI and playback tracking in the YouTube player |
| `extension/background.js` | Calls the backend (`DETECTION_METHOD = "auto"`) |
| `backend/main.py` | FastAPI endpoint, `method=auto` routing, caching |
| `backend/transcript.py` | Fetches English or German transcripts via `youtube-transcript-api` |
| `backend/keyword_detector.py` | Rule-based keyword baseline (`keyword-v4`) |
| `backend/ml_detector.py` | TF-IDF + Logistic Regression detector (`ml-v4`) |
| `backend/embed_detector.py` | Multilingual sentence embeddings + Logistic Regression (`embed-v4`) |
| `backend/segment_merging.py` | Shared logic to merge sponsor snippets into segments |
| `backend/cache.py` | SQLite segment and language cache |
| `backend/collect_dataset.py` | Collects transcripts + SponsorBlock labels via YouTube |
| `backend/convert_external.py` | Converts ScriptSmith parquet data + SponsorBlock labels without YouTube requests |
| `backend/build_external_eval.py` | Splits external German videos into `de_calib` and `de_ext` |
| `backend/check_splits.py` | Verifies zero video overlap across training, calibration, and test folders |
| `backend/train_model.py` | Trains and calibrates `ml` and `embed`; saves only with `--save` |
| `backend/evaluate.py` | Segment-level evaluation (P, R, F1, IoU ≥ 0.5 hits) |
| `backend/plot_results.py` | Generates `docs/results.png` from `docs/results.json` |

## Store version (serverless browser architecture)

In addition to the local Python backend setup above, Sponsor Skip can be built as a **standalone Chrome Web Store extension** (`dist/sponsor-skip-store.zip`) that requires no server, no Python, and no `localhost` permissions:

```mermaid
flowchart LR
    PB["page_bridge.js (MAIN world)<br/>intercepts player timedtext / get_transcript"] -->|"captions"| CS["content.js<br/>button UI + SPA/live/Shorts guards"]
    CS -->|"transcript"| SW["background.js (Service Worker)"]
    SW --> C{"chrome.storage.local<br/>cache (<=200 videos)"}
    C -->|hit| SW
    C -->|miss| D["detector.js<br/>en: ml-v9.json (2.14 MB, HMM)<br/>de: ml-de-v8.json (1.59 MB, HMM)<br/>other: keyword-v8"]
    D --> C
```

- **Transcript & chapter interception (`extension/page_bridge.js`, `extension/transcript.js`)**: captures YouTube's own `pot`-signed `/api/timedtext` XHR/fetch response (with same-origin InnerTube `ANDROID` `/youtubei/v1/player` and `youtubei/v1/get_transcript` fallbacks for `variant=gemini` ASR tracks and pre-roll ad sessions), without changing the user's caption settings. Prefers the manual caption track matching the video's spoken ASR language over translated manual tracks, and extracts YouTube chapters (`multiMarkersPlayerBarRenderer` + description fallback) and video duration per `videoId`.
- **In-browser detection (`extension/detector.js`, `extension/models/ml-v9.json`, `extension/models/ml-de-v8.json`)**: `ml-v9` (EN: 2.14 MB, compact refitted TF-IDF + 8 extra features with gated `prox_after_intro` + 2-state HMM trained on English browser videos + structural post-CTA cap 11 s & early-sponsor pause guard 4.5 s), `ml-de-v8` (DE: 1.59 MB, trained on 134 browser-format German videos with a 2-state HMM + Viterbi decoder), and `keyword-v8` (other languages) run directly in the service worker (**3.74 MB** total uncompressed). Unambiguous sponsor YouTube chapters ("Sponsor", "Werbung", "Ad Read", etc.) are taken directly as boundaries. Python (`store_detector.py`) and JavaScript (`extension/detector.js`) run with exact 100% end-to-end parity across 104 browser videos (`extension/tests/detector.test.js`).
- **Local cache & popup (`extension/background.js`, `extension/popup.html`)**: results are cached in `chrome.storage.local` (up to 200 videos). The popup provides an on/off toggle, detected timestamps for the active video, and data-source attributions.
- **Two builds (`npm run build:store`)**: `extension/` remains the development build (`USE_LOCAL_BACKEND = true`, `http://localhost:8000/*` host permission). `tools/build_extension.js` outputs `dist/store/` and `dist/sponsor-skip-store.zip` (~1.25 MB, v0.8.0) with `USE_LOCAL_BACKEND = false`, zero `localhost` permissions, and minimal permissions (`storage`, `activeTab`, `https://www.youtube.com/*`).
- **Store submission docs**: listing copy (EN/DE), privacy policy (MD/HTML), pre-filled dashboard answers, and screenshot guide live in `store/`.

## Setup and running locally

Requirements: Python 3 (tested with 3.15), Google Chrome.

**Backend**

```bash
cd backend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt   # includes PyTorch, a large download
.venv/bin/python -m pytest                  # 181 tests, no network needed
.venv/bin/uvicorn main:app --reload         # http://localhost:8000
# --reload needs the `watchfiles` package (in requirements.txt). Without it uvicorn polls
# ~13,600 .py files four times a second and keeps one CPU core busy.
```

**Querying the API**

```bash
curl "http://localhost:8000/segments/<video_id>"                # keyword baseline (default)
curl "http://localhost:8000/segments/<video_id>?method=ml"      # TF-IDF classifier
curl "http://localhost:8000/segments/<video_id>?method=embed"   # multilingual embedding classifier
curl "http://localhost:8000/segments/<video_id>?method=auto"    # best detector for transcript language
```

Status codes: `404` (no transcript available), `422` (unknown `method`), `503` (YouTube is blocking transcript requests, or a required model file is missing).

The trained classifiers (`ml-v4.joblib`, `embed-v4.joblib`) are committed in `backend/models/`. The Hugging Face embedding model (`paraphrase-multilingual-MiniLM-L12-v2`, ~0.5 GB) is downloaded automatically on the first `embed` request or training run and cached in `~/.cache/huggingface`.

**Chrome Extension**

1. Open `chrome://extensions` in Chrome.
2. Enable **Developer mode** (top right).
3. Click **Load unpacked** and select the `extension/` folder.
4. After code changes, click the reload icon on the extension card and reload the YouTube tab.

The extension defaults to `DETECTION_METHOD = "auto"` in `extension/background.js`. Change that line to force `"ml"`, `"embed"`, or `"keyword"`.

**Reproducing dataset checks, training, and evaluation (optional)**

```bash
cd backend
.venv/bin/python check_splits.py
.venv/bin/python train_model.py --external-dir data/external/videos_en --embedding-cache /tmp/emb
.venv/bin/python train_model.py --save --external-dir data/external/videos_en --embedding-cache /tmp/emb
.venv/bin/python evaluate.py --english-test-split --external-dir data/external/videos_en --eval-folders de de_ext
.venv/bin/python plot_results.py ../docs/results.json ../docs/results.png
```

To collect or convert data from scratch (note: `collect_dataset.py` makes YouTube requests and can trigger IP rate limits; `convert_external.py` uses local ScriptSmith parquet files without YouTube requests):

```bash
cp .env.example .env   # optional: YOUTUBE_API_KEY for language pre-check
.venv/bin/python collect_dataset.py --count 150 --delay 10
.venv/bin/python convert_external.py --language de --max-videos 100000
.venv/bin/python build_external_eval.py --language de --calib-total 25
.venv/bin/python convert_external.py --language en --max-videos 100000 --max-minutes 10 --delay 0.1
```

`train_model.py` only writes model files when `--save` is passed, and refuses to overwrite an existing `models/*-v{N}.joblib` unless `--force` is given.

## The three detectors and `method=auto`

All detectors operate on transcript snippets (`{text, start, duration}`) and use `segment_merging.py` to merge nearby sponsor snippets (bridging gaps up to 10 s for `ml`/`embed`, dropping segments under 10 s).

1. **Keyword baseline (`keyword-v4`, `backend/keyword_detector.py`)**: matches fixed English and German sponsor phrases (e.g., `"sponsor"`, `"use code"`, `"unterstützt von"`, `"Rabattcode"`, `"mit meinem Code"`). A single hit creates a segment merged within 90 s and padded 5 s before / 30 s after. Requires no model file.
2. **TF-IDF + Logistic Regression (`ml-v4`, `backend/ml_detector.py`)**: classifies each snippet together with 2 neighbouring snippets on each side using word/bigram TF-IDF (`ngram_range=(1, 2)`, `min_df=2`) and `LogisticRegression(class_weight="balanced")` with threshold `0.5`. English only.
3. **Multilingual embeddings + Logistic Regression (`embed-v4`, `backend/embed_detector.py`)**: encodes the same 5-snippet windows into 384-dimensional vectors with [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) and classifies them with `LogisticRegression(class_weight="balanced")`. Trained on English data only, with language-specific probability thresholds calibrated on held-out validation/calibration data (`0.90` for English, `0.85` for German).

**`method=auto` selection rule (`AUTO_METHOD_BY_LANGUAGE` in `backend/main.py`)**

`method=auto` selects the detector with the **highest recall on that language's test set, breaking ties by the most IoU ≥ 0.5 hits**:

- **English (`en`) → `ml-v4`**: highest recall (`0.65` vs. `0.57` for `embed-v4` and `0.43` for `keyword-v4`) and highest F1 (`0.65`) on the English test split.
- **German (`de`) → `embed-v4`**: `keyword-v4` and `embed-v4` tie on recall (`0.24`), and `embed-v4` wins the tie-breaker with twice as many IoU ≥ 0.5 hits (`22/64` vs. `11/64`) on `de_ext`.
- **Other languages → `keyword-v4`** (and `auto` falls back to `keyword-v4` if a model file is missing).

## Dataset and splits

- **Own English dataset (`78` videos)**: collected with `collect_dataset.py` from SponsorBlock `sponsor` (`skip`) segments, split at the video level (80/20, seed `42`) into **62 training videos** and **16 held-out test videos**. Segments shorter than 10 s are filtered out.
- **External English training data (`306` videos used in v4)**: converted from [ScriptSmith/sponsorblock-youtube-metadata-2024](https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024) and labelled via the SponsorBlock API (`convert_external.py`). While 2,306 English videos were converted locally, `ml-v4` and `embed-v4` were trained on `62` own + `306` external videos (validation and test splits remain unchanged).
- **German evaluation sets (`de_ext` and `de_calib`)**: across the entire ScriptSmith dataset there are 113 German caption tracks, 83 original-German videos, and 75 with SponsorBlock sponsor segments. These were split into **`de_ext` (60 test videos, 64 segments)** and **`de_calib` (25 calibration videos: 10 collected directly + 15 from ScriptSmith)**, alongside the older 4-video `data/eval/de` reference set.
- **Leakage prevention**: `backend/check_splits.py` verifies that no `video_id` appears in more than one role (training, calibration, or test). Only `backend/data/video_ids.txt` and eval ID lists are committed; raw transcripts and video JSONs are gitignored.

## Results (v3 vs. v4)

All metrics are computed at the **segment level** (time overlap in seconds against SponsorBlock ground truth) using `evaluate.py`. English models are retrained in memory on the 62 own training videos (v3) or 62 own + 306 external videos (v4) and evaluated on the same 16 held-out test videos.

| Set | Videos | Method | P | R | F1 (pooled) | F1 (mean/video) | Hits (IoU ≥ 0.5) |
|---|---|---|---|---|---|---|---|
| English test split | 16 | keyword-v4 | 0.45 | 0.43 | 0.44 | 0.38 | 8/16 |
| English test split | 16 | ml-v3 → **ml-v4** | 0.78 → 0.65 | 0.37 → 0.65 | 0.51 → **0.65** | 0.52 → 0.64 | 4 → 9/16 |
| English test split | 16 | embed-v3 → **embed-v4** | 0.43 → 0.53 | 0.45 → 0.57 | 0.44 → **0.55** | 0.50 → 0.58 | 8 → 12/16 |
| German `de_ext` | 60 | keyword-v4 | 0.42 | 0.24 | **0.31** | 0.27 | 11/64 |
| German `de_ext` | 60 | ml-v3 → ml-v4 | 0.49 → 0.49 | 0.06 → 0.08 | 0.11 → 0.14 | 0.07 → 0.12 | 3 → 5/64 |
| German `de_ext` | 60 | embed-v3 → **embed-v4** | 0.17 → 0.29 | 0.21 → 0.24 | 0.19 → 0.27 | 0.16 → 0.26 | 14 → **22/64** |
| German `de` (old reference) | 4 | keyword-v4 / ml-v4 / embed-v4 | — | — | 0.39 / 0.30 / 0.21 | — | 1 / 1 / 2 of 4 |

![Precision and recall per method and language (v4, pooled, segment level)](docs/results.png)

*Pooled segment-level precision and recall for v4 (`keyword-v4`, `ml-v4`, `embed-v4`), generated from `docs/results.json` by `backend/plot_results.py`.*

## Why recall matters more than precision here

Unlike SponsorBlock's auto-skip mode, Sponsor Skip **never jumps automatically**—it only shows a **"Skip sponsor"** button and lets the user decide whether to click it.

- **A false positive costs almost nothing**: if the button appears during normal content, the user simply ignores it and keeps watching.
- **A false negative costs the full ad**: if a sponsor read is missed, the button never appears and the user has to watch the ad or scrub manually.

That asymmetry is why `method=auto` optimizes for **recall** (and **IoU ≥ 0.5 segment hits** on ties) rather than precision or F1 alone.

## Cross-lingual transfer

`embed-v4` was **never trained on a single German video**—only its German decision threshold (`0.85`) was calibrated on `de_calib`. Thanks to the multilingual sentence-embedding space, it still finds **22 of 64 German sponsor segments (34.4% IoU ≥ 0.5 hits)** and achieves `0.24` pooled recall on `de_ext`, far outperforming English-only TF-IDF (`ml-v4`: `5/64` hits, `0.08` recall).

Being honest about the numbers: finding roughly one-third of German ads without German training data proves that cross-lingual transfer works in principle, but missing two-thirds of ads—with `0.29` precision—means it is not yet a reliable standalone German detector.

## Error analysis

Inspecting the longest false alarms from `embed` on German videos (`data/eval/de`) revealed a clear pattern:

- The model assigns high sponsor probabilities (`0.83–0.96`) to **promotional or announcement tone** and **channel self-promotion**—for example subscribe/bell calls, links in the video description, or news-style announcements—not exclusively to third-party paid sponsorships.
- Because SponsorBlock separates `sponsor` (paid third-party promotions) from `selfpromo` (channel merch, subscribe calls, own links), those self-promotion detections are genuine false positives against `sponsor` ground truth.
- On English `ml`, TF-IDF also partially overfits to specific sponsor brand names seen in training (`squarespace`, `netflix`, etc.) and misses the middle of sponsor reads where product descriptions vary.

## Known limitations

- **Small English test set**: English metrics rest on **16 held-out test videos** from the 78-video own dataset.
- **Channel-concentrated German set**: `de_ext` (60) and `de_calib` (25) use virtually all German sponsor videos available in ScriptSmith and come from only a few channels (e.g., Mark Reicher, GameStar), so German results reflect those channels more than German YouTube overall.
- **Title-based language heuristic**: for ~40% of external videos without metadata language tags, language was guessed from the video title.
- **Boundary fuzziness**: SponsorBlock timestamps are human-annotated and auto-generated captions overlap and break mid-sentence, creating unavoidable boundary noise.
- **YouTube rate limits**: fetching many transcripts in sequence triggers temporary IP blocks (`503`), which limits live data collection (cached videos are unaffected).
- **Runtime constraints**: requires captions (`404` otherwise), runs locally on `localhost:8000` in Chrome only, and `embed` requires PyTorch plus a ~0.5 GB Hugging Face model download.

## Data sources and licenses

- **SponsorBlock labels**: [SponsorBlock](https://sponsor.ajay.app) data is licensed under [**CC BY-NC-SA 4.0**](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **External transcripts/metadata**: [ScriptSmith/sponsorblock-youtube-metadata-2024](https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024) is licensed under [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/).
- **Consequence for derived artifacts**: because the dataset labels and trained classifiers (`backend/data/video_ids.txt`, `backend/models/ml-v4.joblib`, `backend/models/embed-v4.joblib`) are derived from SponsorBlock data, they are subject to **CC BY-NC-SA 4.0**: **non-commercial use only (NC)**, **attribution required (BY)**, and **share-alike under the same license (SA)**.
- **Code**: [MIT](LICENSE).
- **Embedding model**: [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) (Apache-2.0), downloaded at runtime.
- **Transcripts**: belong to their respective video owners and are not redistributed in this repository.

## Future work

- **v5 on all 2,306 external English videos**: train `ml-v5` and `embed-v5` on the full converted ScriptSmith English snapshot (only 306 were used in v4).
- **`selfpromo` as negative examples**: include SponsorBlock `selfpromo` segments as explicit negative training examples so `embed` and `ml` learn to distinguish third-party sponsors from channel self-promotion.
- **Larger, more diverse test sets**: collect larger independent English and German evaluation sets across more channels.
- **Additional languages**: evaluate and calibrate thresholds for further languages supported by `paraphrase-multilingual-MiniLM-L12-v2`.
- **In-browser multilingual embeddings**: `embed-v7` uses `paraphrase-multilingual-MiniLM-L12-v2` (~0.5 GB PyTorch / >100 MB quantized ONNX), which is too large to bundle in a Chrome Web Store extension and showed no recall advantage over `keyword-v6` on `de_ext` (`0.17` vs `0.17`, with `keyword-v6` hitting `19/64` vs `14/64` at `p90 = 3.01 s` overshoot), so the Store build uses `keyword-v6` for German and keeps browser-side embeddings as future work.
