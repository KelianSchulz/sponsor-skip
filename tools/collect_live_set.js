#!/usr/bin/env node
/**
 * Build browser-format caption datasets (eval live set & browser training sets):
 * captions fetched exactly the way the extension fetches them in Chrome, saved
 * next to SponsorBlock segments (all categories) and YouTube chapters.
 *
 * Two steps:
 *   node tools/collect_live_set.js discover [--per-channel 8] [--candidates-out path]
 *       [--from-metadata] [--language de|en] [--max-metadata 400]
 *       Reads channel RSS feeds in tools/live_channels.json (and optionally
 *       unused ScriptSmith video_metadata rows), keeps videos that are in none
 *       of the existing data folders and have a SponsorBlock "sponsor" segment
 *       (>= 10 s), and writes the candidate list. No YouTube watch page is opened.
 *
 *   node tools/collect_live_set.js collect [--videos id1,id2] [--max 5] [--pause 23]
 *       [--runs 1] [--run-pause 65] [--language en|de] [--max-per-channel N]
 *       [--candidates path] [--out-dir path] [--extension dist/store]
 *       Opens each video in Chromium with the extension loaded, asks page_bridge.js
 *       for caption tracks + chapters + transcript (same postMessage requests as
 *       content.js), and writes <out-dir>/<id>.json.
 *       Strictly enforces: at most 5 videos per run, 20-30 s pause between videos,
 *       >= 60 s pause between runs, and immediate abort (exit code 2) on HTTP 429
 *       or Captcha.
 */

const { execFileSync } = require("child_process");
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
const SPONSORBLOCK_CATEGORIES = ["sponsor", "selfpromo", "interaction", "intro", "outro"];
const MIN_SPONSOR_SECONDS = 10;
const MAX_VIDEOS_PER_RUN = 5;
const MIN_PAUSE_SECONDS = 20;
const MAX_PAUSE_SECONDS = 30;
const MIN_RUN_PAUSE_SECONDS = 60;
const BRIDGE_TIMEOUT_MS = 25000;

// ---------- Pure helpers (exported for tests) ----------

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

// SponsorBlock answer -> { sponsor: [...], selfpromo: [...], interaction: [...], intro: [...], outro: [...] }.
function segmentsByCategoryFromApi(apiSegments) {
  const byCategory = {};
  for (const category of SPONSORBLOCK_CATEGORIES) {
    byCategory[category] = [];
  }
  if (!Array.isArray(apiSegments)) {
    return byCategory;
  }
  for (const item of apiSegments) {
    if (!item || !Object.prototype.hasOwnProperty.call(byCategory, item.category)) {
      continue;
    }
    if (item.actionType && item.actionType !== "skip") {
      continue;
    }
    if (typeof item.votes === "number" && item.votes < 0) {
      continue;
    }
    if (!Array.isArray(item.segment) || item.segment.length < 2) {
      continue;
    }
    const start = Number(item.segment[0]);
    const end = Number(item.segment[1]);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
      continue;
    }
    if (item.category === "sponsor" && end - start < MIN_SPONSOR_SECONDS) {
      continue;
    }
    byCategory[item.category].push({ start: start, end: end });
  }
  for (const category of SPONSORBLOCK_CATEGORIES) {
    byCategory[category].sort((first, second) => first.start - second.start);
  }
  return byCategory;
}

// SponsorBlock answer -> [{start, end}] of the "sponsor" category only.
function sponsorSegmentsFromApi(apiSegments) {
  return segmentsByCategoryFromApi(apiSegments).sponsor;
}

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

function spokenLanguageOf(tracks) {
  for (const track of tracks || []) {
    if (track && track.kind === "asr" && String(track.vssId || "").startsWith("a.")) {
      return shortLanguageCode(track.languageCode);
    }
  }
  return "";
}

// ---------- Existing data ----------

// Every video id already used anywhere (training, eval, external, browser_train, skipped).
function existingVideoIds(ignoredDirs) {
  const ignored = new Set((ignoredDirs || []).map((dir) => path.resolve(dir)));
  const ids = new Set();
  function walk(folder) {
    if (!fs.existsSync(folder)) {
      return;
    }
    if (ignored.has(path.resolve(folder))) {
      return;
    }
    for (const entry of fs.readdirSync(folder, { withFileTypes: true })) {
      const fullPath = path.join(folder, entry.name);
      if (entry.isDirectory()) {
        if (entry.name === "scriptsmith" || entry.name === "live_reference") {
          continue;
        }
        walk(fullPath);
      } else if (entry.name.endsWith(".json") && entry.name.length === 16) {
        ids.add(entry.name.slice(0, 11));
      } else if (entry.name.endsWith(".txt")) {
        for (const line of fs.readFileSync(fullPath, "utf8").split("\n")) {
          const firstToken = line.trim().split(/\s+/)[0];
          if (/^[A-Za-z0-9_-]{11}$/.test(firstToken)) {
            ids.add(firstToken);
          }
        }
      }
    }
  }
  walk(DATA_DIR);
  return ids;
}

function idsInDirectory(dir) {
  const ids = new Set();
  if (!fs.existsSync(dir)) {
    return ids;
  }
  for (const name of fs.readdirSync(dir)) {
    if (name.endsWith(".json") && name.length === 16) {
      ids.add(name.slice(0, 11));
    }
  }
  return ids;
}

function channelCountsInDirectory(dir) {
  const counts = new Map();
  if (!fs.existsSync(dir)) {
    return counts;
  }
  for (const name of fs.readdirSync(dir)) {
    if (!name.endsWith(".json") || name.length !== 16) {
      continue;
    }
    try {
      const record = JSON.parse(fs.readFileSync(path.join(dir, name), "utf8"));
      if (record.channel_id) {
        counts.set(record.channel_id, (counts.get(record.channel_id) || 0) + 1);
      }
      if (record.channel) {
        counts.set(record.channel, (counts.get(record.channel) || 0) + 1);
      }
    } catch {
      // Ignore malformed JSON files.
    }
  }
  return counts;
}

function countLanguagesInDirectory(dir) {
  const counts = {};
  if (!fs.existsSync(dir)) {
    return counts;
  }
  for (const name of fs.readdirSync(dir)) {
    if (!name.endsWith(".json") || name.length !== 16) {
      continue;
    }
    try {
      const record = JSON.parse(fs.readFileSync(path.join(dir, name), "utf8"));
      const lang = record.language || "unknown";
      counts[lang] = (counts[lang] || 0) + 1;
    } catch {
      // Ignore malformed JSON files.
    }
  }
  return counts;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchSponsorBlockCategories(videoId) {
  const url =
    SPONSORBLOCK_URL +
    "?videoID=" +
    encodeURIComponent(videoId) +
    "&categories=" +
    encodeURIComponent(JSON.stringify(SPONSORBLOCK_CATEGORIES));
  let lastError = null;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try {
      const response = await fetch(url);
      if (response.status === 404) {
        return segmentsByCategoryFromApi([]);
      }
      if (!response.ok) {
        throw new Error("SponsorBlock HTTP " + response.status + " for " + videoId);
      }
      return segmentsByCategoryFromApi(await response.json());
    } catch (err) {
      lastError = err;
      if (attempt < 2) {
        await sleep(3000);
      }
    }
  }
  throw lastError;
}

function loadMetadataCandidates(targetLanguage, maxRows) {
  const pythonBin = path.join(ROOT_DIR, "backend", ".venv", "bin", "python");
  const script = [
    "import glob, json, sys, pyarrow.parquet as pq",
    "target_lang = sys.argv[1]",
    "max_rows = int(sys.argv[2])",
    "rows = []",
    "seen = set()",
    "for f in sorted(glob.glob('backend/data/external/scriptsmith/video_metadata/*.parquet')):",
    "    t = pq.read_table(f, columns=['id', 'channel', 'channel_id', 'language'])",
    "    for row in t.to_pylist():",
    "        vid = row['id']",
    "        lang = (row['language'] or '').lower()",
    "        if not vid or vid in seen:",
    "            continue",
    "        if target_lang and not lang.startswith(target_lang):",
    "            continue",
    "        if not target_lang and not (lang.startswith('de') or lang.startswith('en')):",
    "            continue",
    "        seen.add(vid)",
    "        rows.append({'video_id': vid, 'channel': row['channel'], 'channel_id': row['channel_id'], 'channel_language': 'de' if lang.startswith('de') else 'en'})",
    "        if len(rows) >= max_rows:",
    "            break",
    "    if len(rows) >= max_rows:",
    "        break",
    "print(json.dumps(rows))",
  ].join("\n");
  const raw = execFileSync(pythonBin, ["-c", script, targetLanguage || "", String(maxRows)], {
    cwd: ROOT_DIR,
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  return JSON.parse(raw);
}

// ---------- discover ----------

async function discover(options) {
  const candidatesPath = options.candidatesOut || CANDIDATES_PATH;
  const known = existingVideoIds([]);
  const candidates = fs.existsSync(candidatesPath) ? JSON.parse(fs.readFileSync(candidatesPath, "utf8")) : [];
  const candidateIds = new Set(candidates.map((candidate) => candidate.video_id));

  if (!options.metadataOnly) {
    let channels = JSON.parse(fs.readFileSync(CHANNELS_PATH, "utf8")).channels;
    if (options.language) {
      channels = channels.filter((ch) => ch.language === options.language);
    }

    for (const channel of channels) {
      let rss;
      try {
        rss = await fetch("https://www.youtube.com/feeds/videos.xml?channel_id=" + channel.id);
      } catch (err) {
        console.log("skip", channel.name, "RSS error", err.message);
        continue;
      }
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
        let byCategory;
        try {
          byCategory = await fetchSponsorBlockCategories(videoId);
        } catch (err) {
          console.log("  SB error for", videoId, err.message);
          await sleep(500);
          continue;
        }
        await sleep(180);
        if (byCategory.sponsor.length === 0) {
          continue;
        }
        candidates.push({
          video_id: videoId,
          channel: channel.name,
          channel_id: channel.id,
          channel_language: channel.language,
          sponsor_segments: byCategory.sponsor,
          segments_by_category: byCategory,
        });
        candidateIds.add(videoId);
        added += 1;
      }
      if (added > 0) {
        console.log(channel.name, "(" + channel.language + "):", added, "new candidates");
      }
      await sleep(300);
    }
  }

  if (options.fromMetadata) {
    console.log("Checking ScriptSmith metadata videos against SponsorBlock API...");
    const metaRows = loadMetadataCandidates(options.language, options.maxMetadata);
    let checked = 0;
    let added = 0;
    for (const row of metaRows) {
      if (known.has(row.video_id) || candidateIds.has(row.video_id)) {
        continue;
      }
      checked += 1;
      let byCategory;
      try {
        byCategory = await fetchSponsorBlockCategories(row.video_id);
      } catch (err) {
        await sleep(500);
        continue;
      }
      await sleep(150);
      if (byCategory.sponsor.length === 0) {
        continue;
      }
      candidates.push({
        video_id: row.video_id,
        channel: row.channel,
        channel_id: row.channel_id,
        channel_language: row.channel_language,
        sponsor_segments: byCategory.sponsor,
        segments_by_category: byCategory,
      });
      candidateIds.add(row.video_id);
      added += 1;
      if (added >= options.targetMetadataHits) {
        break;
      }
      if (checked % 100 === 0) {
        console.log("  metadata checked:", checked, "added:", added);
        fs.writeFileSync(candidatesPath, JSON.stringify(candidates, null, 2) + "\n");
      }
    }
    console.log("Metadata discovery: checked", checked, "added", added);
  }

  fs.writeFileSync(candidatesPath, JSON.stringify(candidates, null, 2) + "\n");
  console.log("Wrote", candidates.length, "candidates to", candidatesPath);
}

// ---------- collect ----------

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
    const chapters = tracksAnswer && Array.isArray(tracksAnswer.chapters) ? tracksAnswer.chapters : [];
    const videoDuration = tracksAnswer && typeof tracksAnswer.videoDuration === "number" ? tracksAnswer.videoDuration : null;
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
    if (snippets.length === 0) {
      return { error: "empty parsed snippets" };
    }
    const language = shortLanguageCode(answer.language) || shortLanguageCode(selectedTrack.languageCode);
    const trackSummaries = tracks.map((track) => ({
      languageCode: track.languageCode,
      kind: track.kind || "",
      vssId: track.vssId || "",
    }));
    const segmentsByCategory = candidate.segments_by_category || {
      sponsor: candidate.sponsor_segments || [],
      selfpromo: [],
      interaction: [],
      intro: [],
      outro: [],
    };
    return {
      record: {
        video_id: videoId,
        language: language,
        spoken_language: spokenLanguageOf(tracks),
        channel: candidate.channel || null,
        channel_id: channelId || candidate.channel_id || null,
        channel_language: candidate.channel_language || null,
        video_duration: videoDuration,
        chapters: chapters,
        source: answer.source,
        payload_format: detectPayloadFormat(answer.payload),
        track: { languageCode: selectedTrack.languageCode, kind: selectedTrack.kind || "", vssId: selectedTrack.vssId || "" },
        tracks: trackSummaries,
        sponsor_segments: candidate.sponsor_segments || segmentsByCategory.sponsor,
        segments_by_category: segmentsByCategory,
        snippets: snippets,
        raw_payload: answer.payload,
        collected_at: new Date().toISOString(),
      },
    };
  } finally {
    page.off("response", onResponse);
  }
}

function buildQueueForRun(options, outputDir, candidatesPath) {
  const allExisting = existingVideoIds([]);
  const doneInOut = idsInDirectory(outputDir);
  if (options.videos.length > 0) {
    const queue = [];
    for (const videoId of options.videos) {
      queue.push({ video_id: videoId, channel: null, channel_id: null, channel_language: null, sponsor_segments: null, segments_by_category: null });
    }
    return queue.slice(0, Math.min(options.max, MAX_VIDEOS_PER_RUN));
  }
  const candidates = fs.existsSync(candidatesPath) ? JSON.parse(fs.readFileSync(candidatesPath, "utf8")) : [];
  const channelCounts = channelCountsInDirectory(outputDir);
  const perChannelLimit = options.maxPerChannel || 0;

  // Pick diverse channels first (sort candidates by current count in outputDir ascending).
  const eligible = [];
  for (const candidate of candidates) {
    if (doneInOut.has(candidate.video_id) || allExisting.has(candidate.video_id) || candidate.failed) {
      continue;
    }
    if (options.language && candidate.channel_language !== options.language) {
      continue;
    }
    eligible.push(candidate);
  }

  const queue = [];
  const plannedChannelCounts = new Map(channelCounts);
  // Round-robin across channels to maximize channel diversity.
  const byChannel = new Map();
  for (const candidate of eligible) {
    const key = candidate.channel_id || candidate.channel || candidate.video_id;
    if (!byChannel.has(key)) {
      byChannel.set(key, []);
    }
    byChannel.get(key).push(candidate);
  }
  const channelKeys = Array.from(byChannel.keys()).sort((a, b) => {
    const aCount = Math.max(plannedChannelCounts.get(a) || 0, plannedChannelCounts.get(byChannel.get(a)[0].channel || "") || 0);
    const bCount = Math.max(plannedChannelCounts.get(b) || 0, plannedChannelCounts.get(byChannel.get(b)[0].channel || "") || 0);
    return aCount - bCount;
  });

  const targetCount = Math.min(options.max, MAX_VIDEOS_PER_RUN);
  let progressed = true;
  while (queue.length < targetCount && progressed) {
    progressed = false;
    for (const key of channelKeys) {
      if (queue.length >= targetCount) {
        break;
      }
      const list = byChannel.get(key);
      if (!list || list.length === 0) {
        continue;
      }
      const chName = list[0].channel || "";
      const currentCount = Math.max(plannedChannelCounts.get(key) || 0, plannedChannelCounts.get(chName) || 0);
      if (perChannelLimit > 0 && currentCount >= perChannelLimit) {
        continue;
      }
      const next = list.shift();
      queue.push(next);
      plannedChannelCounts.set(key, currentCount + 1);
      if (chName) {
        plannedChannelCounts.set(chName, currentCount + 1);
      }
      progressed = true;
    }
  }
  return queue;
}

async function runSingleBrowserBatch(options, outputDir, candidatesPath) {
  const queue = buildQueueForRun(options, outputDir, candidatesPath);
  if (queue.length === 0) {
    console.log("Nothing to collect.");
    return { done: true, collected: 0, blocked: false };
  }

  const { chromium } = require("playwright");
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "sponsor-skip-live-"));
  const context = await chromium.launchPersistentContext(userDataDir, {
    headless: false,
    args: [`--disable-extensions-except=${options.extensionDir}`, `--load-extension=${options.extensionDir}`],
  });
  let collectedCount = 0;
  try {
    const page = context.pages()[0] || (await context.newPage());
    await page.goto("https://www.youtube.com/", { waitUntil: "domcontentloaded", timeout: 30000 });
    await page.waitForTimeout(1000);
    await dismissConsentIfPresent(page);
    const homeBlock = await checkForCaptchaOrBlock(page);
    if (homeBlock) {
      console.error("STOPPED: " + homeBlock);
      return { done: true, collected: collectedCount, blocked: true };
    }

    for (let index = 0; index < queue.length; index += 1) {
      const candidate = queue[index];
      if (!candidate.segments_by_category || !candidate.sponsor_segments) {
        const byCat = await fetchSponsorBlockCategories(candidate.video_id);
        candidate.segments_by_category = byCat;
        candidate.sponsor_segments = byCat.sponsor;
      }
      console.log("Collecting", candidate.video_id, "(" + (candidate.channel || "?") + ") ...");
      let result = null;
      try {
        result = await collectVideo(page, candidate);
      } catch (error) {
        console.error("STOPPED on " + candidate.video_id + ": " + String(error.message || error).split("\n")[0]);
        return { done: true, collected: collectedCount, blocked: false, networkError: true };
      }
      if (result.blocked) {
        console.error("STOPPED on " + candidate.video_id + ": " + result.blocked);
        return { done: true, collected: collectedCount, blocked: true };
      }
      if (result.error) {
        console.log("  failed:", result.error);
        markCandidateFailed(candidatesPath, candidate.video_id, result.error);
      } else {
        const record = result.record;
        if (options.strictLanguage && options.language && record.language !== options.language) {
          console.log("  skipped language mismatch: expected", options.language, "got", record.language);
          markCandidateFailed(candidatesPath, candidate.video_id, "lang_mismatch:" + record.language);
        } else {
          fs.writeFileSync(path.join(outputDir, candidate.video_id + ".json"), JSON.stringify(record, null, 1) + "\n");
          collectedCount += 1;
          console.log(
            "  saved:",
            record.language,
            "(spoken " + (record.spoken_language || "?") + ")",
            record.source,
            record.payload_format,
            record.snippets.length,
            "snippets,",
            record.chapters.length,
            "chapters, track",
            record.track.vssId || record.track.languageCode
          );
        }
      }
      if (index < queue.length - 1) {
        await page.waitForTimeout(options.pauseMs);
      }
    }
    return { done: false, collected: collectedCount, blocked: false };
  } finally {
    await context.close();
    fs.rmSync(userDataDir, { recursive: true, force: true });
  }
}

async function collect(options) {
  const outputDir = options.outputDir || LIVE_DIR;
  const candidatesPath = options.candidates || CANDIDATES_PATH;
  fs.mkdirSync(outputDir, { recursive: true });

  const totalRuns = options.videos.length > 0 ? 1 : Math.max(1, options.runs);
  for (let runIndex = 0; runIndex < totalRuns; runIndex += 1) {
    if (options.targetLangCount > 0 && options.language) {
      const counts = countLanguagesInDirectory(outputDir);
      const current = counts[options.language] || 0;
      if (current >= options.targetLangCount) {
        console.log("Target reached for", options.language + ":", current, ">=", options.targetLangCount);
        break;
      }
    }
    console.log("=== Run", runIndex + 1, "of", totalRuns, "| counts:", JSON.stringify(countLanguagesInDirectory(outputDir)), "===");
    const outcome = await runSingleBrowserBatch(options, outputDir, candidatesPath);
    if (outcome.blocked) {
      process.exitCode = 2;
      return;
    }
    if (outcome.networkError) {
      process.exitCode = 1;
      return;
    }
    if (outcome.done) {
      break;
    }
    if (options.targetLangCount > 0 && options.language) {
      const counts = countLanguagesInDirectory(outputDir);
      if ((counts[options.language] || 0) >= options.targetLangCount) {
        console.log("Target reached for", options.language + ":", counts[options.language]);
        break;
      }
    }
    if (runIndex < totalRuns - 1) {
      console.log("Waiting", Math.round(options.runPauseMs / 1000), "s before next run...");
      await sleep(options.runPauseMs);
    }
  }
  console.log("Finished collect. Counts in", outputDir + ":", JSON.stringify(countLanguagesInDirectory(outputDir)));
}

function markCandidateFailed(candidatesPath, videoId, reason) {
  if (!fs.existsSync(candidatesPath)) {
    return;
  }
  const candidates = JSON.parse(fs.readFileSync(candidatesPath, "utf8"));
  for (const candidate of candidates) {
    if (candidate.video_id === videoId) {
      candidate.failed = reason;
    }
  }
  fs.writeFileSync(candidatesPath, JSON.stringify(candidates, null, 2) + "\n");
}

function parseArgs(argv) {
  const options = {
    command: argv[2],
    perChannel: 8,
    videos: [],
    max: MAX_VIDEOS_PER_RUN,
    pauseMs: 23000,
    runs: 1,
    runPauseMs: 65000,
    language: null,
    strictLanguage: true,
    maxPerChannel: 0,
    targetLangCount: 0,
    outputDir: null,
    candidates: null,
    candidatesOut: null,
    fromMetadata: false,
    metadataOnly: false,
    maxMetadata: 1500,
    targetMetadataHits: 400,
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
      const pauseSec = Number(argv[++i]);
      if (pauseSec < MIN_PAUSE_SECONDS || pauseSec > MAX_PAUSE_SECONDS) {
        throw new Error(`--pause must be between ${MIN_PAUSE_SECONDS} and ${MAX_PAUSE_SECONDS} seconds.`);
      }
      options.pauseMs = pauseSec * 1000;
    } else if (arg === "--runs") {
      options.runs = Number(argv[++i]);
    } else if (arg === "--run-pause") {
      const runPauseSec = Number(argv[++i]);
      if (runPauseSec < MIN_RUN_PAUSE_SECONDS) {
        throw new Error(`--run-pause must be at least ${MIN_RUN_PAUSE_SECONDS} seconds.`);
      }
      options.runPauseMs = runPauseSec * 1000;
    } else if (arg === "--language") {
      options.language = argv[++i];
    } else if (arg === "--allow-any-language") {
      options.strictLanguage = false;
    } else if (arg === "--max-per-channel") {
      options.maxPerChannel = Number(argv[++i]);
    } else if (arg === "--target-count") {
      options.targetLangCount = Number(argv[++i]);
    } else if (arg === "--out-dir") {
      options.outputDir = path.resolve(argv[++i]);
    } else if (arg === "--candidates") {
      options.candidates = path.resolve(argv[++i]);
    } else if (arg === "--candidates-out") {
      options.candidatesOut = path.resolve(argv[++i]);
    } else if (arg === "--from-metadata") {
      options.fromMetadata = true;
    } else if (arg === "--metadata-only") {
      options.fromMetadata = true;
      options.metadataOnly = true;
    } else if (arg === "--max-metadata") {
      options.maxMetadata = Number(argv[++i]);
    } else if (arg === "--target-metadata-hits") {
      options.targetMetadataHits = Number(argv[++i]);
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

module.exports = {
  SPONSORBLOCK_CATEGORIES,
  detectPayloadFormat,
  segmentsByCategoryFromApi,
  sponsorSegmentsFromApi,
  videoIdsFromRss,
  spokenLanguageOf,
};
