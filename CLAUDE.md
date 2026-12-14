# CLAUDE.md

## Project
A browser extension that shows a "Skip sponsor" button on YouTube videos.
Unlike SponsorBlock (crowdsourced), sponsor segments are detected automatically
from the video transcript by a Python backend.

This is a learning and portfolio project. I am learning agentic programming
and code review. I want to understand every line that gets merged.

## Stack
- `extension/` – Chrome extension, Manifest V3, plain JavaScript (no framework, no build step)
- `backend/` – Python 3, FastAPI, SQLite as cache
- Transcripts: `youtube-transcript-api`
- Tests: pytest (backend)

## Roadmap (one version at a time, never start the next before the current one works)
- v1: Extension only. Hard-coded segment for ONE test video. Skip button appears
  during the segment, click jumps to segment end.
- v2: Backend endpoint `GET /segments/{video_id}`. Fetch transcript, detect sponsor
  segments, cache result in SQLite. Extension calls the backend instead of the
  hard-coded segment. Detection: first a simple keyword baseline, then an LLM-based version.
- v3: Evaluation. Compare detected segments with SponsorBlock data (as ground truth)
  on 20–50 videos. Report precision/recall per method in the README.

## How we work
- Always start in plan mode. Show me the plan before writing code.
- Small steps: one feature per branch, one pull request per feature.
- Never commit or merge without my review.
- Ask before adding a new dependency.
- After each change, tell me how to test it manually.

## Code style
- Variable and function names in English, descriptive.
- Readability over cleverness: write out for-loops instead of list comprehensions,
  avoid deep nesting.
- Short comments that explain WHY, not what.
- When you use a function or syntax that might be new to me, explain it briefly.

## Out of scope
- No user accounts, no submitting segments, no Firefox support (for now).
