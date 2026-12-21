// Runs in YouTube's MAIN world (the page's own JavaScript context) at document_start.
// Why MAIN world: only here can we (1) call movie_player's caption API and
// (2) wrap fetch/XMLHttpRequest so we see the /api/timedtext response the player
// loads itself, with a valid pot token that we could never compute ourselves.
// Talks to content.js (isolated world) via window.postMessage.
//
// The whole file is one IIFE ("immediately invoked function expression") so none of
// our names leak into YouTube's global scope. Under Node (tests) it only exports the
// pure helpers and returns before touching window.

(function () {
  const TRACKS_REQUEST_TYPE = "SPONSOR_SKIP_GET_CAPTION_TRACKS";
  const TRACKS_RESPONSE_TYPE = "SPONSOR_SKIP_CAPTION_TRACKS";
  const TRANSCRIPT_REQUEST_TYPE = "SPONSOR_SKIP_GET_TRANSCRIPT";
  const TRANSCRIPT_RESPONSE_TYPE = "SPONSOR_SKIP_TRANSCRIPT";

  const HIDE_CAPTIONS_CLASS = "sponsor-skip-hide-captions";
  // localStorage keys where YouTube remembers caption preferences
  // (seen live: yt-player-caption-sticky-language, yt-player-caption-persistence).
  const CAPTION_STORAGE_KEY_PATTERN = /caption|subtitle/i;
  const MAX_CAPTURED_VIDEOS = 20;
  // The player may only request captions once playback starts (e.g. after a pre-roll ad).
  const INTERCEPT_TIMEOUT_MS = 6000;
  const PLAYER_READY_ATTEMPTS = 20;
  const PLAYER_READY_DELAY_MS = 150;

  // ---------- Pure helpers (unit-tested in extension/tests/page_bridge.test.js) ----------

  function shortLanguageCode(languageCode) {
    if (typeof languageCode !== "string") {
      return "";
    }
    const trimmed = languageCode.trim();
    return trimmed ? trimmed.split("-")[0].toLowerCase() : "";
  }

  // fetch() accepts a string, a URL object or a Request object.
  function requestInputToUrl(input) {
    if (typeof input === "string") {
      return input;
    }
    if (input && typeof input.url === "string") {
      return input.url;
    }
    if (input && typeof input.href === "string") {
      return input.href;
    }
    return "";
  }

  function parseTimedtextUrl(url) {
    if (typeof url !== "string" || url.indexOf("/api/timedtext") === -1) {
      return null;
    }
    try {
      const parsed = new URL(url, "https://www.youtube.com");
      const videoId = parsed.searchParams.get("v") || "";
      if (!videoId) {
        return null;
      }
      // tlang = the player is showing an auto-translation into that language.
      const language = parsed.searchParams.get("tlang") || parsed.searchParams.get("lang") || "";
      return {
        videoId: videoId,
        language: shortLanguageCode(language),
        isAutoTranslated: parsed.searchParams.has("tlang"),
      };
    } catch (error) {
      return null;
    }
  }

  // XHR can deliver text, parsed JSON or raw bytes depending on responseType.
  function xhrResponseToText(responseType, response, responseText) {
    if (responseType === "" || responseType === "text") {
      return typeof responseText === "string" ? responseText : "";
    }
    if (responseType === "json" && response !== null && response !== undefined) {
      return JSON.stringify(response);
    }
    if (responseType === "arraybuffer" && response instanceof ArrayBuffer) {
      return new TextDecoder("utf-8").decode(response);
    }
    return "";
  }

  // Snapshot of YouTube's caption preferences, so we can put them back exactly.
  function snapshotCaptionStorage(storage) {
    const snapshot = {};
    for (let index = 0; index < storage.length; index++) {
      const key = storage.key(index);
      if (key !== null && CAPTION_STORAGE_KEY_PATTERN.test(key)) {
        snapshot[key] = storage.getItem(key);
      }
    }
    return snapshot;
  }

  function restoreCaptionStorage(storage, snapshot) {
    // Collect first: removing keys while iterating would shift the indices.
    const currentKeys = [];
    for (let index = 0; index < storage.length; index++) {
      const key = storage.key(index);
      if (key !== null && CAPTION_STORAGE_KEY_PATTERN.test(key)) {
        currentKeys.push(key);
      }
    }
    for (const key of currentKeys) {
      if (!Object.prototype.hasOwnProperty.call(snapshot, key)) {
        storage.removeItem(key);
      }
    }
    for (const key of Object.keys(snapshot)) {
      if (storage.getItem(key) !== snapshot[key]) {
        storage.setItem(key, snapshot[key]);
      }
    }
  }

  // Finds getTranscriptEndpoint.params in a watch-page response, but only if that
  // response belongs to videoId (after SPA navigation ytInitialData is stale).
  function findTranscriptParams(watchResponse, videoId) {
    if (!watchResponse || typeof watchResponse !== "object") {
      return null;
    }
    const endpoint = watchResponse.currentVideoEndpoint;
    const responseVideoId = endpoint && endpoint.watchEndpoint ? endpoint.watchEndpoint.videoId : null;
    if (responseVideoId !== videoId) {
      return null;
    }
    // Explicit stack instead of recursion: the response is deeply nested.
    const stack = [watchResponse];
    while (stack.length > 0) {
      const node = stack.pop();
      if (!node || typeof node !== "object") {
        continue;
      }
      const transcriptEndpoint = node.getTranscriptEndpoint;
      if (transcriptEndpoint && typeof transcriptEndpoint.params === "string" && transcriptEndpoint.params) {
        return transcriptEndpoint.params;
      }
      for (const key of Object.keys(node)) {
        stack.push(node[key]);
      }
    }
    return null;
  }

  // Chooses the best track from an InnerTube ANDROID /player captionTracks array
  // matching the track that content.js selected via selectCaptionTrack().
  function pickAndroidCaptionTrack(captionTracks, requestedTrack) {
    if (!Array.isArray(captionTracks) || captionTracks.length === 0) {
      return null;
    }
    const usableTracks = [];
    for (const track of captionTracks) {
      if (
        track &&
        typeof track.baseUrl === "string" &&
        track.baseUrl.length > 0 &&
        typeof track.languageCode === "string"
      ) {
        usableTracks.push(track);
      }
    }
    if (usableTracks.length === 0) {
      return null;
    }

    const reqLang = requestedTrack ? shortLanguageCode(requestedTrack.languageCode) : "";
    const reqKind = requestedTrack && requestedTrack.kind ? requestedTrack.kind : "";

    if (reqLang) {
      // 1. Exact language + kind match (e.g. en + asr, or de + "").
      for (const track of usableTracks) {
        const trackKind = track.kind || "";
        if (shortLanguageCode(track.languageCode) === reqLang && trackKind === reqKind) {
          return track;
        }
      }
      // 2. Same language, prefer manual over ASR.
      for (const track of usableTracks) {
        if (shortLanguageCode(track.languageCode) === reqLang && track.kind !== "asr") {
          return track;
        }
      }
      // 3. Same language, any kind.
      for (const track of usableTracks) {
        if (shortLanguageCode(track.languageCode) === reqLang) {
          return track;
        }
      }
    }

    // 4. First non-translated track.
    for (const track of usableTracks) {
      if (track.baseUrl.indexOf("tlang=") === -1) {
        return track;
      }
    }
    return usableTracks[0];
  }

  function textFromYouTubeLabel(label) {
    if (!label) {
      return "";
    }
    if (typeof label === "string") {
      return label.trim();
    }
    if (typeof label.simpleText === "string") {
      return label.simpleText.trim();
    }
    if (Array.isArray(label.runs)) {
      let combined = "";
      for (const run of label.runs) {
        if (run && typeof run.text === "string") {
          combined += run.text;
        }
      }
      return combined.trim();
    }
    return "";
  }

  // Parses YouTube description timestamps ("0:00 Intro", "1:45 Sponsor", ...) into chapters.
  // Mirrors backend/enrich_metadata.py parse_chapters_from_description().
  function parseChaptersFromDescription(description, durationSeconds) {
    if (typeof description !== "string" || !description || !(durationSeconds > 0)) {
      return [];
    }
    const raw = [];
    const timestampPattern = /(?:^|[\s(\[\-–—|])(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?=$|[\s)\]\-–—|:])/;
    const lines = description.split(/\r?\n/);
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        continue;
      }
      const match = timestampPattern.exec(line);
      if (!match) {
        continue;
      }
      const matchStart = match.index;
      const matchEnd = match.index + match[0].length;
      if (matchStart > 12 && matchEnd < line.length - 3) {
        continue;
      }
      const hours = match[1] ? Number.parseInt(match[1], 10) : 0;
      const minutes = Number.parseInt(match[2], 10);
      const seconds = Number.parseInt(match[3], 10);
      if (minutes >= 60 || seconds >= 60) {
        continue;
      }
      const startSeconds = hours * 3600 + minutes * 60 + seconds;
      const rawTitle = (line.slice(0, matchStart) + " " + line.slice(matchEnd)).trim();
      const title = rawTitle.replace(/^[\s\-–—:|()\[\]•·]+|[\s\-–—:|()\[\]•·]+$/g, "").trim();
      if (title) {
        raw.push({ start: startSeconds, title: title });
      }
    }
    // YouTube requires at least 3 ascending timestamps starting at 0:00.
    if (raw.length < 3 || raw[0].start !== 0) {
      return [];
    }
    for (let i = 1; i < raw.length; i += 1) {
      if (raw[i].start <= raw[i - 1].start) {
        return [];
      }
    }
    if (raw[raw.length - 1].start >= durationSeconds) {
      return [];
    }
    const chapters = [];
    for (let i = 0; i < raw.length; i += 1) {
      const endSeconds = i + 1 < raw.length ? raw[i + 1].start : durationSeconds;
      chapters.push({ title: raw[i].title, start: raw[i].start, end: endSeconds });
    }
    return chapters;
  }

  // Reads chapterRenderer entries from ytInitialData / ytd-watch-flexy.data, verifying videoId
  // so stale SPA data from the previous video is never returned.
  function extractChaptersFromWatchData(watchResponse, videoId, durationSeconds) {
    if (!watchResponse || typeof watchResponse !== "object") {
      return [];
    }
    const endpoint = watchResponse.currentVideoEndpoint;
    const responseVideoId = endpoint && endpoint.watchEndpoint ? endpoint.watchEndpoint.videoId : null;
    if (responseVideoId !== videoId) {
      return [];
    }
    const stack = [watchResponse];
    let descriptionChapters = null;
    let autoChapters = null;
    while (stack.length > 0) {
      const node = stack.pop();
      if (!node || typeof node !== "object") {
        continue;
      }
      const markersMap = node.multiMarkersPlayerBarRenderer && node.multiMarkersPlayerBarRenderer.markersMap;
      if (Array.isArray(markersMap)) {
        for (const entry of markersMap) {
          if (!entry || !entry.value || !Array.isArray(entry.value.chapters)) {
            continue;
          }
          if (entry.key === "DESCRIPTION_CHAPTERS" && entry.value.chapters.length > 0) {
            descriptionChapters = entry.value.chapters;
          } else if (entry.key === "AUTO_CHAPTERS" && entry.value.chapters.length > 0 && autoChapters === null) {
            autoChapters = entry.value.chapters;
          }
        }
      }
      for (const key of Object.keys(node)) {
        const child = node[key];
        if (child && typeof child === "object") {
          stack.push(child);
        }
      }
    }
    const chosen = descriptionChapters || autoChapters;
    if (!chosen || chosen.length === 0) {
      return [];
    }
    const parsed = [];
    for (const item of chosen) {
      const renderer = item && item.chapterRenderer;
      if (!renderer) {
        continue;
      }
      const startMs = Number(renderer.timeRangeStartMillis);
      const title = textFromYouTubeLabel(renderer.title);
      if (Number.isFinite(startMs) && startMs >= 0 && title) {
        parsed.push({ start: startMs / 1000, title: title });
      }
    }
    if (parsed.length === 0) {
      return [];
    }
    parsed.sort(function (first, second) {
      return first.start - second.start;
    });
    const chapters = [];
    for (let i = 0; i < parsed.length; i += 1) {
      const start = parsed[i].start;
      let end = null;
      if (i + 1 < parsed.length) {
        end = parsed[i + 1].start;
      } else if (durationSeconds > start) {
        end = durationSeconds;
      }
      if (end !== null && end > start) {
        chapters.push({ title: parsed[i].title, start: start, end: end });
      }
    }
    return chapters;
  }

  function extractVideoMetadata(playerResponse, watchCandidates, videoId) {
    let videoDuration = null;
    let shortDescription = "";
    if (playerResponse && playerResponse.videoDetails && playerResponse.videoDetails.videoId === videoId) {
      const rawLength = Number(playerResponse.videoDetails.lengthSeconds);
      if (Number.isFinite(rawLength) && rawLength > 0) {
        videoDuration = rawLength;
      }
      if (typeof playerResponse.videoDetails.shortDescription === "string") {
        shortDescription = playerResponse.videoDetails.shortDescription;
      }
    }
    let chapters = [];
    if (Array.isArray(watchCandidates)) {
      for (const candidate of watchCandidates) {
        chapters = extractChaptersFromWatchData(candidate, videoId, videoDuration);
        if (chapters.length > 0) {
          break;
        }
      }
    }
    if (chapters.length === 0 && shortDescription && videoDuration) {
      chapters = parseChaptersFromDescription(shortDescription, videoDuration);
    }
    return { videoDuration: videoDuration, chapters: chapters };
  }

  // Only under Node: no window there. (Checking window first means a stray global
  // named "module" on youtube.com can never switch the bridge off.)
  if (typeof window === "undefined" && typeof module !== "undefined" && module.exports) {
    module.exports = {
      requestInputToUrl: requestInputToUrl,
      parseTimedtextUrl: parseTimedtextUrl,
      xhrResponseToText: xhrResponseToText,
      snapshotCaptionStorage: snapshotCaptionStorage,
      restoreCaptionStorage: restoreCaptionStorage,
      findTranscriptParams: findTranscriptParams,
      pickAndroidCaptionTrack: pickAndroidCaptionTrack,
      parseChaptersFromDescription: parseChaptersFromDescription,
      extractChaptersFromWatchData: extractChaptersFromWatchData,
      extractVideoMetadata: extractVideoMetadata,
    };
    return;
  }

  // ---------- Network interception ----------

  // videoId -> { language, payload, source }  (successful timedtext responses)
  const capturedTranscripts = new Map();
  // URLs the bridge fetches itself (innertube_android baseUrls). The fetch hook sees
  // them too; without this they were cached and later reported as "timedtext".
  const ownRequestUrls = new Set();
  // videoId -> list of callbacks waiting for the next timedtext result (success or error)
  const pendingWaiters = new Map();

  function notifyWaiters(videoId, result) {
    const waiters = pendingWaiters.get(videoId);
    if (!waiters) {
      return;
    }
    pendingWaiters.delete(videoId);
    for (const callback of waiters) {
      callback(result);
    }
  }

  function onTimedtextResponse(url, status, payload, source) {
    const meta = parseTimedtextUrl(url);
    if (meta === null) {
      return;
    }
    // A 429 or an empty 200 is a failure; tell waiters right away instead of letting them time out.
    if (status < 200 || status >= 300 || typeof payload !== "string" || payload.trim() === "") {
      notifyWaiters(meta.videoId, { ok: false, status: status });
      return;
    }
    const entry = {
      language: meta.language,
      payload: payload,
      isAutoTranslated: meta.isAutoTranslated,
      source: source || "timedtext",
    };
    if (capturedTranscripts.size >= MAX_CAPTURED_VIDEOS && !capturedTranscripts.has(meta.videoId)) {
      // A Map iterates in insertion order, so the first key is the oldest.
      capturedTranscripts.delete(capturedTranscripts.keys().next().value);
    }
    capturedTranscripts.set(meta.videoId, entry);
    notifyWaiters(meta.videoId, { ok: true, entry: entry });
  }

  function installNetworkHooks() {
    const originalFetch = window.fetch;
    window.fetch = function (input, init) {
      const promise = originalFetch.apply(this, arguments);
      const url = requestInputToUrl(input);
      if (url.indexOf("/api/timedtext") !== -1) {
        // clone(): a response body can be read only once, and the player still needs it.
        promise
          .then(function (response) {
            const source = ownRequestUrls.has(url) ? "innertube_android" : "timedtext";
            return response.clone().text().then(function (text) {
              onTimedtextResponse(url, response.status, text, source);
            });
          })
          .catch(function () {});
      }
      // Return YouTube's original promise untouched, so the player behaves as without us.
      return promise;
    };

    const originalOpen = XMLHttpRequest.prototype.open;
    const originalSend = XMLHttpRequest.prototype.send;
    // WeakMap: remembers the URL per request object without adding properties to it.
    const timedtextUrlByRequest = new WeakMap();

    XMLHttpRequest.prototype.open = function (method, url) {
      const urlString = requestInputToUrl(url);
      if (urlString.indexOf("/api/timedtext") !== -1) {
        timedtextUrlByRequest.set(this, urlString);
      } else {
        timedtextUrlByRequest.delete(this);
      }
      return originalOpen.apply(this, arguments);
    };

    XMLHttpRequest.prototype.send = function () {
      const url = timedtextUrlByRequest.get(this);
      if (url) {
        this.addEventListener("loadend", function () {
          let text = "";
          try {
            text = xhrResponseToText(this.responseType, this.response, this.responseType === "" || this.responseType === "text" ? this.responseText : null);
          } catch (error) {
            text = "";
          }
          onTimedtextResponse(url, this.status, text, "timedtext");
        });
      }
      return originalSend.apply(this, arguments);
    };
  }

  installNetworkHooks();

  function waitForTimedtext(videoId, timeoutMs) {
    return new Promise(function (resolve) {
      let settled = false;
      function done(result) {
        if (settled) {
          return;
        }
        settled = true;
        clearTimeout(timer);
        const list = pendingWaiters.get(videoId);
        if (list) {
          const index = list.indexOf(done);
          if (index !== -1) {
            list.splice(index, 1);
          }
        }
        resolve(result);
      }
      const timer = setTimeout(function () {
        done({ ok: false, status: 0 });
      }, timeoutMs);
      const list = pendingWaiters.get(videoId) || [];
      list.push(done);
      pendingWaiters.set(videoId, list);
    });
  }

  // ---------- Player access ----------

  function getPlayer() {
    return document.querySelector("#movie_player");
  }

  function readPlayerResponseForVideo(videoId) {
    const player = getPlayer();
    if (player && typeof player.getPlayerResponse === "function") {
      const response = player.getPlayerResponse();
      if (response && response.videoDetails && response.videoDetails.videoId === videoId) {
        return response;
      }
    }
    const initial = window.ytInitialPlayerResponse;
    if (initial && initial.videoDetails && initial.videoDetails.videoId === videoId) {
      return initial;
    }
    return null;
  }

  function extractCaptionTracks(playerResponse) {
    if (!playerResponse || !playerResponse.captions || !playerResponse.captions.playerCaptionsTracklistRenderer) {
      return [];
    }
    const tracks = playerResponse.captions.playerCaptionsTracklistRenderer.captionTracks;
    return Array.isArray(tracks) ? tracks : [];
  }

  async function waitForPlayerResponse(videoId) {
    for (let attempt = 0; attempt < PLAYER_READY_ATTEMPTS; attempt++) {
      const playerResponse = readPlayerResponseForVideo(videoId);
      if (playerResponse !== null) {
        return playerResponse;
      }
      await new Promise(function (resolve) {
        setTimeout(resolve, PLAYER_READY_DELAY_MS);
      });
    }
    return null;
  }

  function isSubtitlesOn(player) {
    try {
      return typeof player.isSubtitlesOn === "function" && Boolean(player.isSubtitlesOn());
    } catch (error) {
      return false;
    }
  }

  function turnCaptionsOff(player) {
    try {
      player.setOption("captions", "track", {});
    } catch (error) {}
    try {
      player.unloadModule("captions");
    } catch (error) {}
  }

  // Option 2: let the player load the captions itself (with its pot token) and read the response.
  async function captureFromPlayer(videoId, track) {
    const cached = capturedTranscripts.get(videoId);
    if (cached) {
      return { ok: true, entry: cached };
    }
    const player = getPlayer();
    if (!player || typeof player.setOption !== "function") {
      return { ok: false, status: 0 };
    }

    // Captions already on: the player loads them anyway. We change nothing the user could see.
    if (isSubtitlesOn(player)) {
      return waitForTimedtext(videoId, INTERCEPT_TIMEOUT_MS);
    }

    // Captions off: switch them on invisibly, wait for the response, switch them off again.
    const storageSnapshot = snapshotCaptionStorage(window.localStorage);
    player.classList.add(HIDE_CAPTIONS_CLASS);
    const resultPromise = waitForTimedtext(videoId, INTERCEPT_TIMEOUT_MS);
    try {
      player.loadModule("captions");
      player.setOption("captions", "track", { languageCode: track.languageCode, kind: track.kind || "" });
      return await resultPromise;
    } catch (error) {
      return { ok: false, status: 0 };
    } finally {
      turnCaptionsOff(player);
      restoreCaptionStorage(window.localStorage, storageSnapshot);
      // The player may apply the caption change a moment later; check once more before un-hiding.
      setTimeout(function () {
        if (isSubtitlesOn(player)) {
          turnCaptionsOff(player);
          restoreCaptionStorage(window.localStorage, storageSnapshot);
        }
        player.classList.remove(HIDE_CAPTIONS_CLASS);
      }, 500);
    }
  }

  // ---------- Option 2b: InnerTube ANDROID /youtubei/v1/player (same path as youtube-transcript-api) ----------
  // Why: YouTube's WEB player omits some variant=gemini ASR tracks from movie_player's
  // tracklist, blocks caption switches during pre-roll ads, and returns 0-byte bodies for
  // exp=xpe timedtext in unauthenticated profiles. The ANDROID player endpoint returns
  // captionTracks without exp=xpe on the same youtube.com origin without touching CC UI.
  // Note: this sends clientName ANDROID, i.e. claims to be YouTube's Android app (the
  // User-Agent stays Chrome's). Checked 2026-12-20 with Android switched off: the player's
  // own pot-signed request returned 200 with 0 bytes, so this fallback is still needed.
  const ANDROID_INNERTUBE_CLIENT = {
    clientName: "ANDROID",
    clientVersion: "20.10.38",
  };

  async function fetchAndroidPlayerTracks(videoId) {
    const apiKey = getYtcfgValue("INNERTUBE_API_KEY");
    if (!apiKey) {
      return { tracks: [], status: 0 };
    }
    try {
      const response = await fetch("/youtubei/v1/player?prettyPrint=false&key=" + encodeURIComponent(apiKey), {
        method: "POST",
        credentials: "omit",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          context: { client: ANDROID_INNERTUBE_CLIENT },
          videoId: videoId,
        }),
      });
      if (!response.ok) {
        return { tracks: [], status: response.status };
      }
      const data = await response.json();
      return { tracks: extractCaptionTracks(data), status: response.status };
    } catch (error) {
      return { tracks: [], status: 0 };
    }
  }

  async function fetchFromAndroidPlayer(videoId, requestedTrack) {
    const playerResult = await fetchAndroidPlayerTracks(videoId);
    const chosenTrack = pickAndroidCaptionTrack(playerResult.tracks, requestedTrack);
    if (chosenTrack === null) {
      return { ok: false, status: playerResult.status };
    }
    try {
      ownRequestUrls.add(chosenTrack.baseUrl);
      const response = await fetch(chosenTrack.baseUrl, { credentials: "omit" });
      if (!response.ok) {
        return { ok: false, status: response.status };
      }
      const payload = await response.text();
      if (typeof payload !== "string" || payload.trim() === "") {
        return { ok: false, status: response.status };
      }
      return {
        ok: true,
        entry: {
          language: shortLanguageCode(chosenTrack.languageCode),
          payload: payload,
          isAutoTranslated: false,
        },
      };
    } catch (error) {
      return { ok: false, status: 0 };
    }
  }

  function shouldPreferAndroidFetch(player, track) {
    if (!player) {
      return true;
    }
    if (player.classList && player.classList.contains("ad-showing")) {
      return true;
    }
    if (track && track.kind === "asr" && typeof player.getOption === "function") {
      try {
        const tracklist = player.getOption("captions", "tracklist");
        if (Array.isArray(tracklist)) {
          let hasAsr = false;
          for (const item of tracklist) {
            if (item && item.kind === "asr") {
              hasAsr = true;
              break;
            }
          }
          if (!hasAsr) {
            return true;
          }
        }
      } catch (error) {
        // Ignore player option errors and fall through to normal path.
      }
    }
    return false;
  }

  // ---------- Option 3: youtubei get_transcript (same request as the "Show transcript" panel) ----------

  function getYtcfgValue(key) {
    if (window.ytcfg && typeof window.ytcfg.get === "function") {
      return window.ytcfg.get(key);
    }
    return null;
  }

  async function fetchGetTranscript(videoId) {
    const watchFlexy = document.querySelector("ytd-watch-flexy");
    const candidates = [watchFlexy ? watchFlexy.data : null, window.ytInitialData];
    let params = null;
    for (const candidate of candidates) {
      params = findTranscriptParams(candidate, videoId);
      if (params !== null) {
        break;
      }
    }
    const context = getYtcfgValue("INNERTUBE_CONTEXT");
    if (params === null || !context) {
      return { ok: false, status: 0 };
    }
    try {
      const response = await fetch("/youtubei/v1/get_transcript?prettyPrint=false", {
        method: "POST",
        credentials: "include",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ context: context, params: params }),
      });
      if (!response.ok) {
        return { ok: false, status: response.status };
      }
      return { ok: true, entry: { language: "", payload: await response.text() } };
    } catch (error) {
      return { ok: false, status: 0 };
    }
  }

  // ---------- Message handling ----------

  async function handleGetTranscript(requestId, videoId, track) {
    const player = getPlayer();
    const requestedLang = track ? shortLanguageCode(track.languageCode) : "";
    const cached = capturedTranscripts.get(videoId);

    let result = null;
    let source = "timedtext";
    let timedtextStatus = 0;

    if (cached && (isSubtitlesOn(player) || !requestedLang || cached.language === requestedLang)) {
      result = { ok: true, entry: cached };
      source = cached.source || "timedtext";
      timedtextStatus = 200;
    } else if (shouldPreferAndroidFetch(player, track)) {
      result = await fetchFromAndroidPlayer(videoId, track);
      source = "innertube_android";
      if (!result.ok) {
        const fromPlayer = await captureFromPlayer(videoId, track);
        timedtextStatus = fromPlayer.ok ? 200 : fromPlayer.status;
        if (fromPlayer.ok) {
          result = fromPlayer;
          source = "timedtext";
        }
      }
    } else {
      const fromPlayer = await captureFromPlayer(videoId, track);
      timedtextStatus = fromPlayer.ok ? 200 : fromPlayer.status;
      if (fromPlayer.ok) {
        result = fromPlayer;
        source = "timedtext";
      } else {
        result = await fetchFromAndroidPlayer(videoId, track);
        source = "innertube_android";
      }
    }

    if (!result || !result.ok) {
      result = await fetchGetTranscript(videoId);
      source = "get_transcript";
    }

    window.postMessage(
      {
        type: TRANSCRIPT_RESPONSE_TYPE,
        requestId: requestId,
        videoId: videoId,
        ok: result.ok,
        source: source,
        timedtextStatus: timedtextStatus,
        status: result.ok ? 200 : result.status,
        language: result.ok ? result.entry.language : "",
        payload: result.ok ? result.entry.payload : "",
      },
      "*"
    );
  }

  async function handleGetCaptionTracks(requestId, videoId) {
    const playerResponse = await waitForPlayerResponse(videoId);
    let tracks = extractCaptionTracks(playerResponse);
    let ok = playerResponse !== null;
    if (tracks.length === 0) {
      const androidResult = await fetchAndroidPlayerTracks(videoId);
      if (androidResult.tracks.length > 0) {
        tracks = androidResult.tracks;
        ok = true;
      }
    }
    const watchFlexy = document.querySelector("ytd-watch-flexy");
    const metadata = extractVideoMetadata(playerResponse, [watchFlexy ? watchFlexy.data : null, window.ytInitialData], videoId);
    window.postMessage(
      {
        type: TRACKS_RESPONSE_TYPE,
        requestId: requestId,
        videoId: videoId,
        ok: ok,
        tracks: tracks,
        chapters: metadata.chapters,
        videoDuration: metadata.videoDuration,
      },
      "*"
    );
  }

  window.addEventListener("message", function (event) {
    if (event.source !== window || !event.data || typeof event.data.videoId !== "string" || !event.data.videoId) {
      return;
    }
    if (event.data.type === TRANSCRIPT_REQUEST_TYPE && event.data.track) {
      handleGetTranscript(event.data.requestId, event.data.videoId, event.data.track);
    } else if (event.data.type === TRACKS_REQUEST_TYPE) {
      handleGetCaptionTracks(event.data.requestId, event.data.videoId);
    }
  });
})();
