# Sponsor Skip

A Chrome extension that shows a **"Skip sponsor"** button on YouTube videos. The sponsor segments are
**detected automatically from the video transcript** by a small Python backend.

> **Status:** learning and portfolio project. v1 (extension) and v2 (backend + three detectors) are done.
> v3 (evaluation on segment level, on English and German videos that were never used for training) is in progress.
> [Results so far](#results-so-far) has snippet-level numbers on English test videos. First, **preliminary**
> segment-level numbers (16 English, 4 German test videos) are in [Evaluation (v3)](#evaluation-v3).

## Contents

- [What it does and why](#what-it-does-and-why)
- [Architecture](#architecture)
- [Setup and running locally](#setup-and-running-locally)
- [The three detectors](#the-three-detectors)
- [Dataset and data decisions](#dataset-and-data-decisions)
- [Results so far](#results-so-far)
- [Evaluation (v3)](#evaluation-v3)
- [Known limitations](#known-limitations)
- [Roadmap and future work](#roadmap-and-future-work)
- [Data source and license](#data-source-and-license)

## What it does and why

While a sponsor segment is playing, a "Skip sponsor" button appears in the player. One click jumps to the end of the segment.

[SponsorBlock](https://sponsor.ajay.app) already does this very well, but it is **crowdsourced**: someone has to watch
the video and mark the segment first. New videos, or videos from small channels, often have no segments yet.

This project tries the other way round: the backend reads the **transcript** and detects sponsor segments by itself, so
it works for any video that has a transcript. SponsorBlock is used only as a source of **training labels** and, in v3,
as the **reference** to measure against (see [Dataset and data decisions](#dataset-and-data-decisions)).

I'm building this to learn agentic programming and code review. Every line that gets merged is one I've reviewed and understood.

## Architecture

```mermaid
flowchart LR
    CS["Content script<br/>(youtube.com)"] -->|"message: getSegments"| SW["Service worker<br/>(background.js)"]
    SW -->|"GET /segments/{id}?method=…"| API["FastAPI<br/>main.py"]
    API --> C{"SQLite cache<br/>(video_id, method)"}
    C -->|hit| API
    C -->|miss| T["Transcript<br/>youtube-transcript-api"]
    T --> D["Detector<br/>keyword | ml | embed"]
    D -->|"store, incl. empty result"| C
```

- **Content script** (`extension/content.js`): watches the video time, shows or hides the button, jumps to the segment
  end on click. YouTube is a single-page app and reuses the same `<video>` element when you click to the next video,
  so the script tracks which video the loaded segments belong to.
- **Service worker** (`extension/background.js`): the only part that talks to the backend. A content script runs in
  youtube.com's context, and Chrome blocks its requests to `localhost` (CORS / Private Network Access). The service
  worker runs in the extension's own context and is allowed to through `host_permissions`.
- **Backend** (`backend/main.py`): `GET /segments/{video_id}?method=keyword|ml|embed|auto` returns `[{start, end}, …]` in
  seconds. It fetches an English or German transcript.
- **Detectors** (`keyword_detector.py`, `ml_detector.py`, `embed_detector.py`): turn the transcript into segments, see
  [The three detectors](#the-three-detectors).
- **Cache** (`backend/cache.py`): SQLite with key `(video_id, method)`. The method name carries a version
  (`keyword-v4`, `ml-v4`, `embed-v4`), so a retrained model never serves results of the old one. "No sponsor found" is
  cached too, because it is a real result. A missing transcript or a YouTube block is not cached, because both can
  change later.

| File | Responsibility |
|---|---|
| `extension/content.js`, `content.css` | Skip button in the player |
| `extension/background.js` | Calls the backend |
| `backend/main.py` | Endpoint, picks the detector, uses the cache |
| `backend/transcript.py` | Fetches the transcript (`en` or `de`) as plain `{text, start, duration}` dicts plus its language |
| `backend/keyword_detector.py` | Keyword baseline |
| `backend/ml_detector.py` | TF-IDF + Logistic Regression detector |
| `backend/embed_detector.py` | Multilingual sentence embeddings + Logistic Regression detector |
| `backend/segment_merging.py` | Merges sponsor snippets into segments (shared by all detectors) |
| `backend/cache.py` | SQLite cache |
| `backend/collect_dataset.py` | Builds the training dataset from SponsorBlock labels |
| `backend/train_model.py` | Calibrates and compares `ml` and `embed` on the same split; saves both models only with `--save` |
| `backend/evaluate.py` | Segment-level evaluation of all three detectors (v3) |

## Setup and running locally

Requirements: Python 3 (tested with 3.15), Google Chrome.

**Backend**

```bash
cd backend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt   # includes PyTorch, a large download
.venv/bin/python -m pytest                  # all tests, no network needed
.venv/bin/uvicorn main:app --reload         # http://localhost:8000
```

```bash
curl "http://localhost:8000/segments/<video_id>"                # keyword baseline (default)
curl "http://localhost:8000/segments/<video_id>?method=ml"      # TF-IDF classifier
curl "http://localhost:8000/segments/<video_id>?method=embed"   # multilingual embedding classifier
curl "http://localhost:8000/segments/<video_id>?method=auto"    # best detector for the transcript language
```

`method=auto` picks the detector by transcript language (`AUTO_METHOD_BY_LANGUAGE` in `backend/main.py`: currently
`en` → `ml`, `de` and others → `keyword`, chosen by pooled F1 in the evaluation below). The response's `method` field
names the detector that actually ran (e.g. `ml-v4`). If the chosen model file is missing, `auto` falls back to
`keyword` instead of answering `503`.

The trained classifiers for `ml` and `embed` are in `backend/models/`. The embedding model used by `embed`
(~0.5 GB) is **not** in the repository: it is downloaded from Hugging Face on the first `embed` request (or the first
training run) and then loaded from `~/.cache/huggingface`. The first `embed` request takes about 10 s for that reason.

Status codes:
- `404`: the video has no transcript.
- `422`: unknown `method`.
- `503`: YouTube is blocking transcript requests right now (try again later), or the model file for `ml`/`embed` is missing.

**Extension**

1. Open `chrome://extensions` in Chrome.
2. Turn on "Developer mode" (top right).
3. Click "Load unpacked" and select the `extension/` folder.
4. After changing code: click the reload arrow on the extension card, then reload the YouTube tab.

The extension uses `method=auto`. To force one detector, change `DETECTION_METHOD` in `extension/background.js`.

**Rebuilding the dataset and models (optional)**

```bash
cd backend
cp .env.example .env                              # optional: add a YouTube Data API key (language pre-check)
.venv/bin/python collect_dataset.py --count 150 --delay 10
.venv/bin/python train_model.py                   # calibrates and compares ml and embed, writes nothing
.venv/bin/python train_model.py --method embed    # only one of them
.venv/bin/python train_model.py --save            # same, and saves models/ml-vN.joblib and models/embed-vN.joblib (incl. German threshold from data/eval/de_calib)
.venv/bin/python train_model.py --save --external-dir data/external/videos_en --embedding-cache /tmp/emb   # how ml-v4/embed-v4 were trained
.venv/bin/python evaluate.py --english-test-split # segment-level evaluation, see Evaluation (v3)
.venv/bin/python evaluate.py --english-test-split --external-dir data/external/videos_en --eval-folders de de_ext   # v4 rows
.venv/bin/python evaluate.py --english-test-split --ml-model models/ml-v3.joblib --embed-model models/embed-v3.joblib --eval-folders de de_ext   # v3 rows
```

Evaluation sets (videos that must never be used for training; `collect_dataset.py` refuses to start if one video is in
two folders):

```bash
.venv/bin/python collect_dataset.py --language de --output-dir data/eval/de_calib --count 10 --delay 10  # German threshold calibration only
.venv/bin/python collect_dataset.py --language de --output-dir data/eval/de --count 20 --delay 10        # German test set
.venv/bin/python collect_dataset.py --language en --output-dir data/eval/en --count 25 --delay 10        # English test set
.venv/bin/python evaluate.py --per-video          # evaluates data/eval/en and data/eval/de (never de_calib)
.venv/bin/python plot_results.py ../docs/results.json ../docs/results.png   # chart for this README
```

German collection needs `YOUTUBE_API_KEY` in `.env` (language pre-check), because only a few percent of SponsorBlock
videos are German.

Without any YouTube request, more German (and English) videos come from the timed captions of the
[ScriptSmith/sponsorblock-youtube-metadata-2024](https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024)
dataset (CC BY 4.0; parquet files in `data/external/scriptsmith/subtitles/` and `video_metadata/`), labelled with SponsorBlock:

```bash
.venv/bin/python convert_external.py --language de --max-videos 100000   # all German videos -> data/external/videos_de/
.venv/bin/python build_external_eval.py --language de --calib-total 25    # -> data/eval/de_calib (25) + data/eval/de_ext (rest)
.venv/bin/python convert_external.py --language en --max-videos 100000 --max-minutes 10 --delay 0.1   # more English training data
.venv/bin/python check_splits.py                  # fails if a video is in training, calibration and/or test at once
```

The whole dataset has only 113 German caption tracks; 75 original-German videos have SponsorBlock sponsor segments
(60 in `de_ext`, 15 added to `de_calib`). Many come from few channels (e.g. GameStar, Mark Reicher), so German
numbers say more about these channels than about German YouTube in general.

`train_model.py` writes a model **only with `--save`**. Without it, it measures, prints the comparison table and ends
with `Nothing saved. Use --save to write models/embed-vN.joblib`. This way an experiment can never overwrite the
committed model by accident. Before saving a new model, increase `DETECTOR_VERSION` in `ml_detector.py` /
`embed_detector.py`, so the cache does not serve results of the old model under the new one; `--save` refuses to
replace an existing model file unless `--force` is given. `ml` is saved as the bare Pipeline and keeps the fixed
threshold 0.5. External videos (`--external-dir`) are added to the *fit* part only, so validation and test videos stay
the same; both scripts stop if a training video is also a test or calibration video.

YouTube blocks an IP after too many transcript requests in a row. `collect_dataset.py` stops cleanly when that happens.
Run the same command again later and it continues where it stopped; videos that are already saved or were rejected
(listed with the reason in `data/skipped_video_ids.txt`) are not requested again.

## The three detectors

All detectors take the transcript snippets (`{text, start, duration}`) and return segments. All use
`segment_merging.py` to turn single sponsor snippets into segments.

**1. Keyword baseline** (`keyword_detector.py`, `keyword-v4`)
- Looks for fixed phrases in English and German, for example "sponsor", "use code", "sign up", ".com/",
  "unterstützt von", "in Kooperation mit", "Rabattcode", "mit meinem Code".
- Hits less than 90 s apart are merged into one block, because a sponsor read is one continuous part of the video
  (the sponsor's name at the start, the code at the end).
- One hit is enough for a block. The block is extended by 5 s before the first hit and 30 s after the last one,
  because keywords usually sit at the start of a read and the read continues after them.
- These rules and the added English phrases were chosen on the 62 **training** videos (`keyword-v3` with "2 hits,
  45 s, no padding" found nothing in 51 of them) and checked once on the test sets.
- Deliberately simple: it is the baseline the classifiers have to beat.

**2. TF-IDF + Logistic Regression** (`ml_detector.py`, `ml-v4`)
- Every transcript snippet is classified as sponsor / not sponsor.
- A single snippet often has only a few words ("use code"). So each snippet is classified **together with its 2
  neighbours on each side**. The same function builds this text for training and for detection, so both are guaranteed
  to see the same input.
- Features: TF-IDF over words and word pairs (`ngram_range=(1, 2)`, `min_df=2`).
- Classifier: Logistic Regression with `class_weight="balanced"`, because only ~5.5 % of snippets are sponsor.
  Without it, the model could look good by almost always answering "no sponsor".
- English only: TF-IDF knows only the words it has seen in training, so it cannot work on German transcripts.

**3. Multilingual embeddings + Logistic Regression** (`embed_detector.py`, `embed-v4`)
- Same snippet windows and the same classifier settings as `ml`, but instead of word weights each window is turned
  into a 384-number vector by the multilingual sentence-embedding model
  [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).
- **Trained on English data only.** The embedding model maps sentences with the same meaning to similar vectors across
  50+ languages ("this video is sponsored by" ≈ "dieses Video wird gesponsert von"). The idea (cross-lingual transfer)
  is that the classifier therefore also recognises German sponsor reads without a single German training example.
  Whether that works is what v3 measures on German videos.
- Only the small classifier and its thresholds are saved (`models/embed-v4.joblib`, a few KB); the embedding model
  itself is not trained.

**From snippets to segments** (`ml` and `embed`, shared code): a snippet counts as sponsor when its probability reaches
the model's threshold. Gaps of up to 10 s are bridged, because the models often miss single snippets in the middle of
a sponsor read. Segments shorter than 10 s are dropped.

**Threshold calibration.** A fixed threshold of 0.5 fits some models badly (`embed-v1` had a precision of 0.22 with it).
`train_model.py` therefore splits the training videos once more into *fit* and *validation* videos, trains on the fit
videos and picks the threshold (0.05, 0.10, …, 0.95) with the best F1 on the validation videos. The test videos are
never used for this choice, otherwise the test numbers would be too optimistic.
- `embed`: the chosen threshold (currently 0.90) is saved together with the classifier.
- `ml`: the calibrated threshold is only measured. The endpoint keeps using 0.5 (also in `ml-v4`).
- That threshold is calibrated on **English** validation videos. German gets its own `embed` threshold, **0.85**
  (`embed-v4`; `embed-v3` had 0.75 from 10 videos), chosen with the same rule on the 25 German calibration videos in
  `data/eval/de_calib/` for exactly the final classifier (`train_model.py --save` does this step too). It is stored in
  the same model file (`embed-v4`) as
  `thresholds_by_language`; the classifier itself is unchanged. The detector picks the
  threshold by the transcript language. See [Evaluation (v3)](#evaluation-v3) for why.

Why not an LLM (the original plan): these models are fast, free and run offline, and the TF-IDF model can be read
directly: its learned word weights show what it reacts to.

## Dataset and data decisions

- **Labels from SponsorBlock.** `collect_dataset.py` draws a random sample of videos through SponsorBlock's
  hash-prefix endpoint (`/api/skipSegments/{4 hex chars}`), which returns all videos whose hashed ID starts with that
  prefix. A fixed seed makes the sample reproducible. It keeps only segments with category `sponsor` and action type
  `skip` that the community has not voted down.
- **English training data only.** TF-IDF learns words. With a small dataset, mixing languages would spread the few
  examples per word over several languages. An optional **language pre-check via the YouTube Data API v3** skips videos
  whose language is set to something else before any transcript is requested. Videos without a language set are still
  tried.
- **Cross-lingual transfer instead of German training data.** German enters the project only through the `embed`
  detector, which is trained on English only and **tested** on German. This keeps the question clean: does the
  classifier transfer to a language it has never seen?
- **Segments under 10 s are removed.** A manual check found 4.6 s of intro music labelled as "sponsor". Real sponsor
  reads are almost always longer.
- **Label rule and fuzzy edges.** A snippet is labelled sponsor when its **middle** lies inside a SponsorBlock segment.
  At the edges this is unavoidably fuzzy:
  - SponsorBlock times are set by hand.
  - Auto-generated captions overlap in time and don't break at sentence boundaries.

  Example: "100% free. So book today." is clearly part of the ad, but its middle lies 0.06 s after the labelled segment end.
- **Train/test split on video level** (80/20, fixed seed). Snippets of the same video share the sponsor name, the
  speaker and the wording. Splitting on snippet level would put parts of the same ad into both training and test and
  make the numbers look better than they are.
- **Calibration data is never test data.** Thresholds are chosen on validation videos taken from the training videos
  only. For the German evaluation, the same rule holds: the German videos in `data/eval/de_calib/` are used only to
  calibrate a German threshold and are **never** counted as test results; the German test videos are in `data/eval/de/`.
- **Current size:** 78 English videos, 47,869 snippets, of which 2,639 (5.5 %) are sponsor.
- **What is in the repository:** only the list of video IDs (`backend/data/video_ids.txt`). Transcripts and the labelled
  JSON files are not shared, see [Data source and license](#data-source-and-license).

## Results so far

*All numbers in this section are **snippet level** (every transcript snippet counted as right or wrong) on held-out
**English** test videos from `train_model.py`. They are not what the user sees; that is measured in v3.*

**How `ml` developed with more data** (threshold 0.5)

| Model | Videos | Train / test videos | Test snippets (sponsor) | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| `ml-v1` | 24 | 19 / 5 | 2,578 (198) | 0.56 | 0.35 | 0.43 |
| `ml-v2` | 41 | 33 / 8 | 3,530 (269) | 0.49 | 0.47 | 0.48 |
| `ml-v3` | 78 | 62 / 16 | 9,525 (573) | 0.69 | 0.35 | 0.46 |

The split is made on the dataset of that time, so **the test videos differ per row** (5 → 8 → 16). The rows are not a
strict before/after comparison. More data mainly made the test set larger and therefore the numbers more reliable.

**`ml` vs. `embed` on the same videos** (78 videos, `ml-v3` setup vs. the `embed` classifier of `embed-v2`, which
`embed-v3` keeps unchanged)

| | |
|---|---|
| Fit / validation / test videos | 50 / 12 / 16 |
| Test snippets | 9,525 (573 sponsor) |
| Test snippets at a label border | 29 |

| Method | Threshold (from validation) | TP | FP | FN | Precision | Recall | F1 | F1 at 0.5 |
|---|---|---|---|---|---|---|---|---|
| `ml` (TF-IDF) | 0.40 | 265 | 164 | 308 | 0.62 | 0.46 | 0.53 | 0.46 |
| `embed` | 0.90 | 215 | 345 | 358 | 0.38 | 0.38 | 0.38 | 0.32 |

How to read these numbers:
- **Calibration helps both.** With a threshold chosen on 12 validation videos, F1 rises from 0.46 to 0.53 (`ml`) and
  from 0.32 to 0.38 (`embed`). For `embed` it cuts the false alarms from 1,333 to 345.
- **On English, `ml` is still better.** TF-IDF can use exact sponsor words and names; the embedding model only sees the
  general meaning of a window. The point of `embed` is German, where `ml` cannot work at all.
- **The `ml` row is measured only.** The endpoint still serves `ml-v3` with the threshold 0.5 (the "F1 at 0.5" column).
- **Overfitting on individual sponsors (`ml`).** The words with the highest weights include generic sponsor signals
  (`sponsor`, `code`, `link`, `com`, `website`), but also names of single sponsors from the training videos
  (`squarespace`, `netflix`, `therapist`, `insurance`, `coffee`). The model partly learns *which* sponsors appeared
  instead of *how* sponsor reads sound.
- **Recall problem in the middle of a sponsor read.** The models usually find the start ("this video is sponsored
  by …") but miss much of the product description in the middle, whose words differ for every sponsor. On segment
  level, the 10 s gap bridging partly makes up for this.
- **Small validation set.** The threshold is chosen on 12 videos, so it is itself a rough estimate.

## Evaluation (v3)

v3 compares the final **segments** of `keyword`, `ml` and `embed` with the SponsorBlock segments, per language, on
videos that were **never** used to train the model that is measured. The script is `evaluate.py`.

Metrics, all computed from time overlap in seconds:
- **Precision** = overlap with SponsorBlock segments / seconds detected as sponsor.
- **Recall** = overlap with SponsorBlock segments / seconds of true sponsor segments.
- **F1** = harmonic mean of precision and recall.
- **Segments hit (IoU ≥ 0.5)** = share of true segments for which a detected segment covers at least half of their
  union (intersection over union). This is closer to what the user sees: does the button show up for this ad at all?

<!-- EVAL-RESULTS:START -->
> **PRELIMINARY.** Segment level, on **16 English** and **4 German** test videos. These are first impressions with
> wide error margins, not final results.

| Language | Method | Videos | No true segment | No detection | P (mean/video) | R (mean/video) | F1 (mean/video) | P (pooled) | R (pooled) | F1 (pooled) | Segments hit (IoU ≥ 0.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| en (test split) | keyword | 16 | 0 | 4 | 0.45 | 0.51 | 0.38 | 0.45 | 0.43 | 0.44 | 0.50 (8/16) |
| en (test split) | ml | 16 | 0 | 0 | 0.82 | 0.44 | 0.52 | 0.78 | 0.37 | 0.51 | 0.25 (4/16) |
| en (test split) | embed | 16 | 0 | 1 | 0.63 | 0.54 | 0.49 | 0.42 | 0.45 | 0.44 | 0.50 (8/16) |
| de | keyword | 4 | 0 | 2 | 0.33 | 0.50 | 0.25 | 0.32 | 0.50 | 0.39 | 0.25 (1/4) |
| de | ml | 4 | 0 | 2 | 0.50 | 0.35 | 0.29 | 0.46 | 0.31 | 0.37 | 0.25 (1/4) |
| de | embed | 4 | 0 | 0 | 0.48 | 0.72 | 0.51 | 0.12 | 0.74 | 0.20 | 0.50 (2/4) |

Produced with `evaluate.py --english-test-split` (`keyword-v4`, `ml-v3`, `embed-v3`). With `keyword-v3` the keyword
rows were: English P 1.00 / R 0.02 (0/16 hit, 14 videos without detection), German nothing detected (0/4).

![Precision and recall per method and language (pooled, segment level, preliminary)](docs/results.png)

*Pooled precision and recall from the table above. Drawn by `backend/plot_results.py` from `docs/results.json`;
Every value is defined here; "–" would mean undefined (e.g. no detection at all).*

- **"mean/video"** averages the per-video values (videos where a value is undefined are left out, "–" = no value at
  all); **"pooled"** adds up the seconds of all videos first, so long videos weigh more.
- **English (`en (test split)`)**: there are no separate English evaluation videos yet. These are the 16 test videos
  that `train_model.py` holds back (`split_videos(videos, 0.2, 42)`, the same 16 as in
  [Results so far](#results-so-far)). The shipped `ml-v3` and `embed-v3` were trained on **all** 78 videos, including
  these 16, so measuring them here would be measuring on training data. `evaluate.py --english-test-split` therefore
  **retrains** `ml` and the `embed` classifier in memory on the other **62** videos (same code and settings, nothing
  saved) and evaluates on the 16. `ml` uses its threshold 0.5 like `ml-v3`; `embed` uses the English threshold 0.90
  from `embed-v3`, which was chosen on validation videos inside the 62. `keyword` needs no training.
- **German (`de`)**: the shipped models (trained on English only, so no German video was ever used for training);
  `embed` uses the German threshold 0.75 from `de_calib`. **Only 4 test videos**, because YouTube blocked the IP during
  collection. One video more or less changes these numbers a lot.

**v3 vs. v4** (v4 = the same code with **306 more English training videos** from the external dataset; `ml-v4` and
`embed-v4` ship). Pooled segment-level P / R / F1 and IoU hits. English: same 16 test videos, retrained in memory on
62 own videos (v3) or 62 own + 306 external (v4). German: the shipped models; `de_ext` = 60 German test videos from the
external dataset (none of them in training or `de_calib`, checked by `check_splits.py`).

| Set | Method | Videos | P | R | F1 (pooled) | F1 (mean/video) | Hits (IoU ≥ 0.5) |
|---|---|---|---|---|---|---|---|
| en (test split) | keyword-v4 | 16 | 0.45 | 0.43 | 0.44 | 0.38 | 8/16 |
| en (test split) | ml-v3 | 16 | 0.78 | 0.37 | 0.51 | 0.52 | 4/16 |
| en (test split) | **ml-v4** | 16 | 0.65 | 0.65 | **0.65** | 0.64 | 9/16 |
| en (test split) | embed-v3 | 16 | 0.43 | 0.45 | 0.44 | 0.50 | 8/16 |
| en (test split) | embed-v4 | 16 | 0.53 | 0.57 | 0.55 | 0.58 | 12/16 |
| de_ext | **keyword-v4** | 60 | 0.42 | 0.24 | **0.31** | 0.27 | 11/64 |
| de_ext | ml-v3 | 60 | 0.49 | 0.06 | 0.11 | 0.07 | 3/64 |
| de_ext | ml-v4 | 60 | 0.49 | 0.08 | 0.14 | 0.12 | 5/64 |
| de_ext | embed-v3 | 60 | 0.17 | 0.21 | 0.19 | 0.16 | 14/64 |
| de_ext | embed-v4 | 60 | 0.29 | 0.24 | 0.27 | 0.26 | 22/64 |
| de (reference) | keyword-v4 | 4 | 0.32 | 0.50 | 0.39 | 0.25 | 1/4 |
| de (reference) | ml-v3 | 4 | 0.46 | 0.31 | 0.37 | 0.29 | 1/4 |
| de (reference) | ml-v4 | 4 | 0.32 | 0.27 | 0.30 | 0.28 | 1/4 |
| de (reference) | embed-v3 | 4 | 0.12 | 0.74 | 0.20 | 0.51 | 2/4 |
| de (reference) | embed-v4 | 4 | 0.13 | 0.66 | 0.21 | 0.34 | 2/4 |

Best by pooled F1: English `ml-v4` (0.65; `embed-v4` finds more ads by IoU, 12/16); German (`de_ext`) still
`keyword-v4` (0.31) ahead of `embed-v4` (0.27), which hits twice as many ads (22 vs. 11 of 64).
<!-- EVAL-RESULTS:END -->

**Evaluation data so far.** YouTube blocked the IP after 14 German evaluation videos: 10 are in `data/eval/de_calib/`
(only for calibrating a German threshold) and 4 in `data/eval/de/` (test). There are **no separate English evaluation
videos yet**; the English rows above use the held-out test split of the training data instead. Any German number from
4 test videos is a first impression, not a result.

**A first German diagnosis** (one video, `-zpI91CBaCc`, sponsor read at 412–488 s):
- `embed` gives the snippets inside the sponsor read probabilities of **0.5–0.87**, but all of them lie
  **below the English-calibrated threshold of 0.90**, so nothing is detected. This is why German gets its own threshold, calibrated on `de_calib`.
- `keyword` misses common German phrasings such as "mit meinem Code", "Link ist in der Beschreibung" and
  "fürs Sponsern". `keyword-v3` adds some of them ("mit meinem Code", "Link ist in der Beschreibung", "sponsern").

## Known limitations

- **YouTube IP blocks during data collection.** Fetching many transcripts in a row gets the IP blocked for a while
  (the endpoint then answers `503`). This is the main bottleneck for building training and evaluation sets. Normal use
  is less affected, because after the first request per video the cache answers.
- **Small German evaluation set.** 10 calibration + 4 test videos so far; German numbers will have wide error margins.
- **Thresholds are language-specific.** A threshold calibrated on English does not fit German (see the diagnosis
  above). Each language needs its own calibration videos, which in turn must never be used as test videos.
- **English-only training.** `ml` gives poor results on German transcripts. `embed` is meant to transfer, but that is
  measured on only 4 German test videos so far. The keyword baseline knows English and German phrases, but misses many
  variants: `keyword-v3` detected nothing in 14 of 16 English and in all 4 German test videos; `keyword-v4` (one hit
  is enough, padding) still finds nothing in 4 of 16 English and 2 of 4 German test videos.
- **`embed` has many false alarms.** Its pooled precision is 0.42 on English and 0.12 on German (see the preliminary
  table): in some videos it marks several minutes as sponsor.
- **Label noise.** SponsorBlock labels are set by people: edges are a few seconds off, and some labels are wrong. Both
  training and evaluation inherit this noise.
- **Needs a transcript.** Videos without captions can't be analysed.
- **Large dependency.** `embed` needs PyTorch and a ~0.5 GB model download.
- **Local only, Chrome only.** The backend runs on `localhost:8000`.

## Roadmap and future work

- ✅ **v1:** extension with a hard-coded segment for one test video.
- ✅ **v2a:** backend endpoint, transcript fetching, keyword baseline, SQLite cache. The extension uses the backend.
- ✅ **v2b:** dataset from SponsorBlock labels (78 videos), TF-IDF + Logistic Regression, `?method=keyword|ml`.
  The extension uses `ml`.
- ✅ **Cross-lingual detector:** multilingual embeddings + Logistic Regression, trained on English only, `?method=embed`.
  Threshold calibrated on validation videos (`embed-v2`), plus a German threshold (`embed-v3`).
- ⏳ **v3: evaluation on segment level.** `evaluate.py`, per-language thresholds and more German keywords
  (`keyword-v3`) are done; preliminary numbers on 16 English and 4 German test videos. Still missing: larger English
  and German test sets of 20–30 videos each that are never used for training.

Future work (after v3, not started):
- Collect the missing evaluation videos (English, more German) in small batches spread over time, to stay below
  YouTube's limit.
- Use the calibrated threshold for `ml` too (as a new `ml` version, so the cache does not mix it with `ml-v4`).
- Reduce the sponsor-name overfitting of `ml`, for example with more videos and more different sponsors.
- Improve recall in the middle of sponsor reads, for example with a wider snippet window.

## Data source and license

**Sponsor segment labels:** [SponsorBlock](https://sponsor.ajay.app). Its [database page](https://sponsor.ajay.app/database)
states: *"The API and database follow CC BY-NC-SA 4.0 unless you have explicit permission."* This project has no
separate permission, so [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) applies to the
SponsorBlock data used here. In short: give credit to SponsorBlock (**BY**), no commercial use (**NC**), and share
material derived from the data under the same license (**SA**). The database page also links an attribution template.

- **Code:** [MIT](LICENSE).
- **Files derived from SponsorBlock data:** `backend/data/video_ids.txt` and the trained classifiers in
  `backend/models/` are provided under **CC BY-NC-SA 4.0**, the license of the SponsorBlock data they are derived from.
  This is a cautious reading of the license, not legal advice.
- **Embedding model:** [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
  by sentence-transformers, Apache-2.0. Downloaded at runtime, not redistributed here.
- **Transcripts** belong to the respective video owners and are not part of this repository (neither the training
  transcripts nor the evaluation transcripts).
