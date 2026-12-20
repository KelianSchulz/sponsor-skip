#!/usr/bin/env node
/**
 * Build a "live" evaluation set: captions fetched exactly the way the extension
 * fetches them in the browser, saved next to SponsorBlock's sponsor times.
 *
 * Why: all training and eval data so far came from youtube-transcript-api in
 * Python. The extension gets its captions through page_bridge.js in Chrome
 * (player interception, innertube_android or get_transcript), possibly in a
 * different format and with other snippet boundaries. This set measures the
 * detectors on what the browser really sees.
 *
 * Two steps:
 *   node tools/collect_live_set.js discover [--per-channel 8]
 *       Reads the channel RSS feeds in tools/live_channels.json, keeps videos that
 *       are in none of the existing data folders and have a SponsorBlock "sponsor"
 *       segment, and writes backend/data/live_candidates.json. No video page is opened.
 *   node tools/collect_live_set.js collect [--videos id1,id2] [--max 5] [--pause 20] [--extension dist/store]
 *       Opens each video in Chromium with the extension loaded, asks page_bridge.js
 *       for the caption tracks and the transcript (same postMessage requests as
 *       content.js), and writes backend/data/eval/live/<id>.json.
 *       Without --videos it takes the next not yet collected candidates.
 *       Stops at once on HTTP 429 or a Captcha. At most 5 videos per run.
 */

const fs = require("fs");
const os = require("os");
const path = require("path");
const { dismissConsentIfPresent, checkForCaptchaOrBlock } = require("./browser_test.js");
const { selectCaptionTrack, parseTranscriptPayload, shortLanguageCode } = require("../extension/transcript.js");

const ROOT_DIR = path.resolve(__dirname, "..");
const DATA_DIR = path.join(ROOT_DIR, "backend", "data");
const LIVE_DIR = path.join(DATA_DIR, "eval", "live");
const CANDIDATES_PATH = path.join(DATA_DIR, "live_candidates.json");
const CHANNELS_PATH = path.join(__dirname, "live_channels.json");
const SPONSORBLOCK_URL = "https://sponsor.ajay.app/api/skipSegments";
const MAX_VIDEOS_PER_RUN = 5;
const BRIDGE_TIMEOUT_MS = 25000;

// ---------- Pure helpers (exported for tests) ----------

// "json3" = player / innertube json3, "srv3" = <timedtext format="3">, "srv1" = <transcript><text>,
// "get_transcript" = youtubei transcript panel JSON.
function detectPayloadFormat(payload) {
  const text = String(payload || "").trimStart();
  if (text.startsWith("{")) {
    return text.indexOf('"events"') !== -1 ? "json3" : "get_transcript";
  }
  if (text.indexOf('<timedtext format="3"') !== -1) {
    return "srv3";
  }
  if (text.indexOf("<transcript") !== -1 || text.indexOf("<text ") !== -1) {
    return "srv1";
  }
  return "unknown";
}

// SponsorBlock answer -> [{start, end}] of the "sponsor" category only (same as collect_dataset.py).
function sponsorSegmentsFromApi(apiSegments) {
  const segments = [];
  if (!Array.isArray(apiSegments)) {
    return segments;
  }
  for (const item of apiSegments) {
    if (item && item.category === "sponsor" && Array.isArray(item.segment)) {
      segments.push({ start: item.segment[0], end: item.segment[1] });
    }
  }
  segments.sort((first, second) => first.start - second.start);
  return segments;
}

// Video ids from RSS XML (<yt:videoId>...</yt:videoId>).
function videoIdsFromRss(xml) {
  const ids = [];
  const pattern = /<yt:videoId>([A-Za-z0-9_-]{11})<\/yt:videoId>/g;
  let match = pattern.exec(xml);
  while (match !== null) {
    ids.push(match[1]);
    match = pattern.exec(xml);
  }
  return ids;
}

// The spoken language: the first auto-generated (ASR) track that is not a translation.
function spokenLanguageOf(tracks) {
  for (const track of tracks || []) {
    if (track && track.kind === "asr" && String(track.vssId || "").startsWith("a.")) {
      return shortLanguageCode(track.languageCode);
    }
  }
  return "";
}

// ---------- Existing data ----------

// Every video id already used anywhere (training, eval, external, skipped), so the live set is truly new.
function existingVideoIds() {
  const ids = new Set();
  function walk(folder) {
    if (!fs.existsSync(folder)) {
      return;
    }
    for (const entry of fs.readdirSync(folder, { withFileTypes: true })) {
      const fullPath = path.join(folder, entry.name);
      if (entry.isDirectory()) {
        if (fullPath !== LIVE_DIR) {
          walk(fullPath);
        }
      } else if (entry.name.endsWith(".json") && entry.name.length === 16) {
        ids.add(entry.name.slice(0, 11));
      } else if (entry.name.endsWith(".txt")) {
        for (const line of fs.readFileSync(fullPath, "utf8").split("\n")) {
          const trimmed = line.trim();
          if (/^[A-Za-z0-9_-]{11}$/.test(trimmed)) {
            ids.add(trimmed);
          }
        }
      }
    }
  }
  walk(DATA_DIR);
  return ids;
}

function collectedLiveIds() {
  const ids = new Set();
  if (fs.existsSync(LIVE_DIR)) {
    for (const name of fs.readdirSync(LIVE_DIR)) {
      if (name.endsWith(".json")) {
        ids.add(name.slice(0, -5));
      }
    }
  }
  return ids;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchSponsorSegments(videoId) {
  const url = SPONSORBLOCK_URL + "?videoID=" + encodeURIComponent(videoId) + "&categories=" + encodeURIComponent('["sponsor"]');
  const response = await fetch(url);
  if (response.status === 404) {
    return [];
  }
  if (!response.ok) {
    throw new Error("SponsorBlock HTTP " + response.status + " for " + videoId);
  }
  return sponsorSegmentsFromApi(await response.json());
}

// ---------- discover ----------

async function discover(options) {
  const channels = JSON.parse(fs.readFileSync(CHANNELS_PATH, "utf8")).channels;
  const known = existingVideoIds();
  const candidates = fs.existsSync(CANDIDATES_PATH) ? JSON.parse(fs.readFileSync(CANDIDATES_PATH, "utf8")) : [];
  const candidateIds = new Set(candidates.map((candidate) => candidate.video_id));

  for (const channel of channels) {
    const rss = await fetch("https://www.youtube.com/feeds/videos.xml?channel_id=" + channel.id);
    if (rss.status === 429) {
      console.error("HTTP 429 on RSS - stopping discovery");
      break;
    }
    if (!rss.ok) {
      console.log("skip", channel.name, "RSS HTTP", rss.status);
      continue;
    }
    const ids = videoIdsFromRss(await rss.text()).slice(0, options.perChannel);
    let added = 0;
    for (const videoId of ids) {
      if (known.has(videoId) || candidateIds.has(videoId)) {
        continue;
      }
      const sponsorSegments = await fetchSponsorSegments(videoId);
      await sleep(300);
      if (sponsorSegments.length === 0) {
        continue;
      }
      candidates.push({
        video_id: videoId,
        channel: channel.name,
        channel_language: channel.language,
        sponsor_segments: sponsorSegments,
      });
      candidateIds.add(videoId);
      added += 1;
    }
    console.log(channel.name, "(" + channel.language + "):", added, "new candidates");
    await sleep(1000);
  }
  fs.writeFileSync(CANDIDATES_PATH, JSON.stringify(candidates, null, 2) + "\n");
  console.log("Wrote", candidates.length, "candidates to", CANDIDATES_PATH);
}

// ---------- collect ----------

// Sends one request to page_bridge.js in the page's MAIN world and waits for its answer,
// exactly like content.js does (content.js runs in the isolated world, but uses the same messages).
async function bridgeRequest(page, requestType, responseType, videoId, extraFields) {
  return page.evaluate(
    ({ requestType, responseType, videoId, extraFields, timeoutMs }) =>
      new Promise((resolve) => {
        const requestId = "live-" + Math.random().toString(36).slice(2);
        const timer = setTimeout(() => {
          window.removeEventListener("message", onMessage);
          resolve(null);
        }, timeoutMs);
        function onMessage(event) {
          if (event.source !== window || !event.data || event.data.type !== responseType || event.data.requestId !== requestId) {
            return;
          }
          clearTimeout(timer);
          window.removeEventListener("message", onMessage);
          resolve(event.data);
        }
        window.addEventListener("message", onMessage);
        window.postMessage(Object.assign({ type: requestType, requestId: requestId, videoId: videoId }, extraFields), "*");
      }),
    { requestType, responseType, videoId, extraFields, timeoutMs: BRIDGE_TIMEOUT_MS }
  );
}

async function collectVideo(page, candidate) {
  const videoId = candidate.video_id;
  let blocked = null;
  const onResponse = (response) => {
    const url = response.url();
    if (response.status() === 429 && (url.includes("youtube.com/api/timedtext") || url.includes("/youtubei/"))) {
      blocked = "HTTP 429 on " + url.split("?")[0];
    }
  };
  page.on("response", onResponse);
  try {
    await page.goto("https://www.youtube.com/watch?v=" + videoId, { waitUntil: "domcontentloaded", timeout: 30000 });
    await dismissConsentIfPresent(page);
    const blockReason = await checkForCaptchaOrBlock(page);
    if (blockReason) {
      return { blocked: blockReason };
    }
    await page.waitForSelector("video.html5-main-video", { timeout: 15000 });

    const tracksAnswer = await bridgeRequest(page, "SPONSOR_SKIP_GET_CAPTION_TRACKS", "SPONSOR_SKIP_CAPTION_TRACKS", videoId, {});
    const tracks = tracksAnswer && Array.isArray(tracksAnswer.tracks) ? tracksAnswer.tracks : [];
    const selectedTrack = selectCaptionTrack(tracks);
    if (!selectedTrack) {
      return { blocked: blocked, error: "no caption track" };
    }
    const trackFields = { languageCode: selectedTrack.languageCode, kind: selectedTrack.kind || "" };
    const answer = await bridgeRequest(page, "SPONSOR_SKIP_GET_TRANSCRIPT", "SPONSOR_SKIP_TRANSCRIPT", videoId, { track: trackFields });
    if (blocked) {
      return { blocked: blocked };
    }
    if (!answer || !answer.ok) {
      return { error: "transcript failed: " + (answer ? answer.source + " " + answer.status : "timeout") };
    }
    const channelId = await page
      .evaluate(() => {
        const player = document.querySelector("#movie_player");
        const response = player && player.getPlayerResponse ? player.getPlayerResponse() : null;
        return response && response.videoDetails ? response.videoDetails.channelId : null;
      })
      .catch(() => null);

    const snippets = parseTranscriptPayload(answer.payload);
    // Same rule as content.js: the bridge's language wins over the requested one.
    const language = shortLanguageCode(answer.language) || shortLanguageCode(selectedTrack.languageCode);
    const trackSummaries = tracks.map((track) => ({
      languageCode: track.languageCode,
      kind: track.kind || "",
      vssId: track.vssId || "",
    }));
    return {
      record: {
        video_id: videoId,
        language: language,
        spoken_language: spokenLanguageOf(tracks),
        channel: candidate.channel || null,
        channel_id: channelId,
        channel_language: candidate.channel_language || null,
        source: answer.source,
        payload_format: detectPayloadFormat(answer.payload),
        track: { languageCode: selectedTrack.languageCode, kind: selectedTrack.kind || "", vssId: selectedTrack.vssId || "" },
        tracks: trackSummaries,
        sponsor_segments: candidate.sponsor_segments,
        snippets: snippets,
        raw_payload: answer.payload,
        collected_at: new Date().toISOString(),
      },
    };
  } finally {
    page.off("response", onResponse);
  }
}

async function collect(options) {
  const outputDir = options.outputDir || LIVE_DIR;
  fs.mkdirSync(outputDir, { recursive: true });
  const done = collectedLiveIds();
  let queue = [];
  if (options.videos.length > 0) {
    for (const videoId of options.videos) {
      queue.push({ video_id: videoId, channel: null, channel_language: null, sponsor_segments: null });
    }
  } else {
    const candidates = fs.existsSync(CANDIDATES_PATH) ? JSON.parse(fs.readFileSync(CANDIDATES_PATH, "utf8")) : [];
    queue = candidates.filter((candidate) => !done.has(candidate.video_id) && !candidate.failed);
    if (options.language) {
      queue = queue.filter((candidate) => candidate.channel_language === options.language);
    }
  }
  queue = queue.slice(0, Math.min(options.max, MAX_VIDEOS_PER_RUN));
  if (queue.length === 0) {
    console.log("Nothing to collect.");
    return;
  }

  // Required here, not at the top: the pure helpers are used in unit tests without Playwright.
  const { chromium } = require("playwright");
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "sponsor-skip-live-"));
  const context = await chromium.launchPersistentContext(userDataDir, {
    headless: false,
    args: [`--disable-extensions-except=${options.extensionDir}`, `--load-extension=${options.extensionDir}`],
  });
  try {
    const page = context.pages()[0] || (await context.newPage());
    await page.goto("https://www.youtube.com/", { waitUntil: "domcontentloaded", timeout: 30000 });
    await page.waitForTimeout(1000);
    await dismissConsentIfPresent(page);
    const homeBlock = await checkForCaptchaOrBlock(page);
    if (homeBlock) {
      console.error("STOPPED: " + homeBlock);
      process.exitCode = 2;
      return;
    }

    for (let index = 0; index < queue.length; index += 1) {
      const candidate = queue[index];
      if (!candidate.sponsor_segments) {
        candidate.sponsor_segments = await fetchSponsorSegments(candidate.video_id);
      }
      console.log("Collecting", candidate.video_id, "...");
      let result = null;
      try {
        result = await collectVideo(page, candidate);
      } catch (error) {
        // Network or page errors are not the video's fault: stop the run, retry later.
        console.error("STOPPED on " + candidate.video_id + ": " + String(error.message || error).split("\n")[0]);
        process.exitCode = 1;
        return;
      }
      if (result.blocked) {
        console.error("STOPPED on " + candidate.video_id + ": " + result.blocked);
        process.exitCode = 2;
        return;
      }
      if (result.error) {
        console.log("  failed:", result.error);
        markCandidateFailed(candidate.video_id, result.error);
      } else {
        const record = result.record;
        fs.writeFileSync(path.join(outputDir, candidate.video_id + ".json"), JSON.stringify(record, null, 1) + "\n");
        console.log(
          "  saved:",
          record.language,
          "(spoken " + (record.spoken_language || "?") + ")",
          record.source,
          record.payload_format,
          record.snippets.length,
          "snippets, track",
          record.track.vssId || record.track.languageCode
        );
      }
      if (index < queue.length - 1) {
        await page.waitForTimeout(options.pauseMs);
      }
    }
  } finally {
    await context.close();
    fs.rmSync(userDataDir, { recursive: true, force: true });
  }
}

function markCandidateFailed(videoId, reason) {
  if (!fs.existsSync(CANDIDATES_PATH)) {
    return;
  }
  const candidates = JSON.parse(fs.readFileSync(CANDIDATES_PATH, "utf8"));
  for (const candidate of candidates) {
    if (candidate.video_id === videoId) {
      candidate.failed = reason;
    }
  }
  fs.writeFileSync(CANDIDATES_PATH, JSON.stringify(candidates, null, 2) + "\n");
}

function parseArgs(argv) {
  const options = {
    command: argv[2],
    perChannel: 8,
    videos: [],
    max: MAX_VIDEOS_PER_RUN,
    pauseMs: 20000,
    language: null,
    outputDir: null,
    extensionDir: path.join(ROOT_DIR, "dist", "store"),
  };
  for (let i = 3; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--per-channel") {
      options.perChannel = Number(argv[++i]);
    } else if (arg === "--videos") {
      options.videos = argv[++i].split(",").filter(Boolean);
    } else if (arg === "--max") {
      options.max = Number(argv[++i]);
    } else if (arg === "--pause") {
      options.pauseMs = Number(argv[++i]) * 1000;
    } else if (arg === "--language") {
      options.language = argv[++i];
    } else if (arg === "--out-dir") {
      // e.g. backend/data/live_reference: videos that ARE in the training/eval data,
      // collected through the browser only to compare both caption sources directly.
      options.outputDir = path.resolve(argv[++i]);
    } else if (arg === "--extension") {
      options.extensionDir = path.resolve(argv[++i]);
    }
  }
  if (options.videos.length > MAX_VIDEOS_PER_RUN) {
    throw new Error("At most " + MAX_VIDEOS_PER_RUN + " videos per run.");
  }
  return options;
}

if (require.main === module) {
  const options = parseArgs(process.argv);
  let run = null;
  if (options.command === "discover") {
    run = discover(options);
  } else if (options.command === "collect") {
    run = collect(options);
  } else {
    console.log("Usage: node tools/collect_live_set.js discover|collect [options]  (see the comment at the top)");
    process.exit(1);
  }
  run.catch((error) => {
    console.error(error);
    process.exit(1);
  });
}

module.exports = { detectPayloadFormat, sponsorSegmentsFromApi, videoIdsFromRss, spokenLanguageOf };
