# CLAUDE.md

## Project
A browser extension that shows a "Skip sponsor" button on YouTube videos.
Unlike SponsorBlock (crowdsourced), sponsor segments are detected automatically
from the video transcript by a Python backend.

This is a learning and portfolio project. I am learning agentic programming
and code review. I want to understand every line that gets merged.

**Status: Completed.** No new features or models are planned.

## Stack
- `extension/` – Chrome extension, Manifest V3, plain JavaScript (no framework, no build step)
- `backend/` – Python 3, FastAPI, SQLite as cache
- Transcripts: `youtube-transcript-api`
- Sponsor labels for training/evaluation: public SponsorBlock API (sponsor.ajay.app)
- External captions: ScriptSmith/sponsorblock-youtube-metadata-2024 (parquet via `pyarrow`)
- Optional for dataset collection: YouTube Data API v3 (language pre-check),
  key in `backend/.env` (see `backend/.env.example`)
- ML: scikit-learn (`ml`), `sentence-transformers` / PyTorch (`embed`)
- Charts & tests: matplotlib, pytest (backend)

## Roadmap (completed)
- v1 (done): Extension only. Hard-coded segment for ONE test video. Skip button appears
  during the segment, click jumps to segment end.
- v2a (done): Backend endpoint `GET /segments/{video_id}`. Fetch transcript, detect sponsor
  segments with a keyword baseline, cache result in SQLite (`keyword-v1`..`keyword-v4`).
  Extension calls the backend instead of the hard-coded segment.
- v2b (done): Trained classifier instead of an LLM.
  1. Dataset script: collect transcripts of English videos with sponsor segments,
     labelled with sponsor times from the public SponsorBlock API.
  2. Training script: classify every transcript snippet as sponsor / not sponsor with
     TF-IDF + Logistic Regression (scikit-learn). Train/test split on video level.
  3. `ml_detector.py` and `embed_detector.py` (multilingual sentence embeddings +
     Logistic Regression for cross-lingual transfer to German).
- v3 (done): Segment-level evaluation (`evaluate.py`) comparing `keyword`, `ml`, and `embed`
  against SponsorBlock ground truth on held-out English and German test sets.
- v4 (done): External English training data (`ml-v4`, `embed-v4`), external German eval/calib
  sets (`de_ext`, `de_calib`), `check_splits.py`, `method=auto` (English → `ml`, German → `embed`),
  and final README + chart.

## How we work
- Small steps: one feature or task per branch, one pull request per branch.
- Always run `pytest` before merging; PRs are merged once `pytest` is green on the branch.
- Ask before adding a new dependency.
- Keep `check_splits.py` green whenever touching dataset/eval scripts.

## Code style
- Variable and function names in English, descriptive.
- Readability over cleverness: write out for-loops instead of list comprehensions,
  avoid deep nesting.
- Short comments that explain WHY, not what.
- When you use a function or syntax that might be new to me, explain it briefly.

## Out of scope
- No user accounts, no submitting segments, no Firefox support.
