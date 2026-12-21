// v2: sponsor segments come from the local backend (via background.js).
const HIDDEN_CLASS = "sponsor-skip-hidden";

// The video element we already attached our listener to.
// Remembered so we never attach the same listener twice.
let videoWithListener = null;
let skipButton = null;
let skipDurationLabel = null;

// Which video the segments below belong to, and the segments themselves
// as a list of {start, end} in seconds.
let currentVideoId = null;
let currentSegments = [];
// The segment we are currently inside, so the click knows where to jump.
let activeSegment = null;
let extensionEnabled = true;

function getCurrentVideoId() {
  if (window.location.pathname.startsWith("/shorts/")) {
    return null;
  }
  // URLSearchParams parses the "?v=...&t=..." part of the URL for us.
  const params = new URLSearchParams(window.location.search);
  return params.get("v");
}

function isLiveStream() {
  const player = document.querySelector("#movie_player");
  if (!player) {
    return false;
  }
  if (player.classList.contains("ytp-live")) {
    return true;
  }
  const liveBadge = player.querySelector(".ytp-live-badge");
  return Boolean(liveBadge && !liveBadge.hasAttribute("disabled") && liveBadge.offsetParent !== null);
}

function reportTabStatus(videoId, status, method, segments) {
  try {
    chrome.runtime.sendMessage({
      type: "setTabStatus",
      videoId: videoId,
      status: status,
      method: method || null,
      segments: segments || [],
    });
  } catch {
    // Ignore if extension context was invalidated.
  }
}

function syncButtonDataset(segments, source) {
  if (skipButton === null) {
    return;
  }
  if (Array.isArray(segments)) {
    skipButton.dataset.segments = JSON.stringify(segments);
  } else {
    delete skipButton.dataset.segments;
  }
  if (source) {
    skipButton.dataset.transcriptSource = source;
  }
}

function showButton(remainingSeconds) {
  if (skipButton === null) {
    return;
  }
  if (skipDurationLabel !== null) {
    const nextLabel = "· " + Math.max(1, Math.round(remainingSeconds)) + " s";
    if (skipDurationLabel.textContent !== nextLabel) {
      skipDurationLabel.textContent = nextLabel;
    }
  }
  skipButton.removeAttribute("aria-hidden");
  skipButton.removeAttribute("tabindex");
  skipButton.classList.remove(HIDDEN_CLASS);
}

function hideButton() {
  if (skipButton === null) {
    return;
  }
  // Drop focus before hiding so keyboard focus never lingers on an invisible control.
  if (document.activeElement === skipButton) {
    skipButton.blur();
  }
  skipButton.setAttribute("aria-hidden", "true");
  skipButton.tabIndex = -1;
  skipButton.classList.add(HIDDEN_CLASS);
}

function createArrowIcon() {
  const svgNs = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNs, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", "18");
  svg.setAttribute("height", "18");
  svg.setAttribute("aria-hidden", "true");
  svg.classList.add("sponsor-skip-icon");

  const path = document.createElementNS(svgNs, "path");
  path.setAttribute("fill", "currentColor");
  // Simple skip-forward arrow + bar (no YouTube logo).
  path.setAttribute("d", "M6 18l8.5-6L6 6v12zm10-12v12h2V6h-2z");
  svg.appendChild(path);
  return svg;
}

function stopPlayerPropagation(event) {
  // Prevent YouTube's player from treating button interactions as play/pause, seek, or fullscreen.
  event.stopPropagation();
}

function createSkipButton(player, video) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "sponsor-skip-button " + HIDDEN_CLASS;
  button.setAttribute("aria-label", "Skip sponsor");
  button.setAttribute("aria-hidden", "true");
  button.tabIndex = -1;

  const textSpan = document.createElement("span");
  textSpan.className = "sponsor-skip-label";
  textSpan.textContent = "Skip sponsor";

  const durationSpan = document.createElement("span");
  durationSpan.className = "sponsor-skip-duration";
  // Hidden from screen readers so the ticking countdown does not interrupt the button label.
  durationSpan.setAttribute("aria-hidden", "true");
  skipDurationLabel = durationSpan;

  button.appendChild(textSpan);
  button.appendChild(durationSpan);
  button.appendChild(createArrowIcon());

  button.addEventListener("pointerdown", stopPlayerPropagation);
  button.addEventListener("mousedown", stopPlayerPropagation);
  button.addEventListener("dblclick", stopPlayerPropagation);
  button.addEventListener("keydown", function (event) {
    if (event.key === "Enter" || event.key === " ") {
      // Prevent Space/Enter from also triggering YouTube's global play/pause shortcut.
      event.stopPropagation();
    }
  });
  button.addEventListener("keyup", function (event) {
    if (event.key === " ") {
      event.stopPropagation();
    }
  });

  button.addEventListener("click", function (event) {
    event.stopPropagation();
    if (activeSegment === null) {
      return;
    }
    video.currentTime = activeSegment.end;
    activeSegment = null;
    hideButton();
  });

  // Inside #movie_player (not <body>) so it stays positioned in normal, theater, and fullscreen.
  player.appendChild(button);
  return button;
}

function findSegmentAt(timeInSeconds) {
  for (const segment of currentSegments) {
    if (timeInSeconds >= segment.start && timeInSeconds < segment.end) {
      return segment;
    }
  }
  return null;
}

function onTimeUpdate(event) {
  const video = event.target;

  // YouTube reuses the same <video> element when you navigate to another video.
  // Segments of the previous video must not be used for the new one.
  if (getCurrentVideoId() !== currentVideoId) {
    activeSegment = null;
    hideButton();
    return;
  }

  activeSegment = findSegmentAt(video.currentTime);
  if (activeSegment !== null) {
    showButton(activeSegment.end - video.currentTime);
  } else {
    hideButton();
  }
}

const CAPTION_REQUEST_TYPE = "SPONSOR_SKIP_GET_CAPTION_TRACKS";
const CAPTION_RESPONSE_TYPE = "SPONSOR_SKIP_CAPTION_TRACKS";
const TRANSCRIPT_REQUEST_TYPE = "SPONSOR_SKIP_GET_TRANSCRIPT";
const TRANSCRIPT_RESPONSE_TYPE = "SPONSOR_SKIP_TRANSCRIPT";
// page_bridge.js polls the player for up to 3 s.
const TRACKS_TIMEOUT_MS = 4000;
// page_bridge.js waits up to 6 s for the player's timedtext response, then tries get_transcript.
const TRANSCRIPT_TIMEOUT_MS = 15000;
let nextBridgeRequestId = 1;

function sendMessageAsync(message) {
  return new Promise(function (resolve) {
    chrome.runtime.sendMessage(message, function (response) {
      if (chrome.runtime.lastError) {
        resolve({ ok: false, error: chrome.runtime.lastError.message });
        return;
      }
      resolve(response);
    });
  });
}

// Sends one request to page_bridge.js (MAIN world) and waits for the matching answer.
// Resolves with null on timeout, so callers never hang.
function requestFromBridge(requestType, responseType, videoId, extraFields, timeoutMs) {
  return new Promise(function (resolve) {
    const requestId = nextBridgeRequestId++;
    let settled = false;

    function finish(result) {
      if (settled) {
        return;
      }
      settled = true;
      clearTimeout(timer);
      window.removeEventListener("message", onMessage);
      resolve(result);
    }

    function onMessage(event) {
      if (event.source !== window || !event.data || event.data.type !== responseType) {
        return;
      }
      if (event.data.requestId !== requestId || event.data.videoId !== videoId) {
        return;
      }
      finish(event.data);
    }

    const timer = setTimeout(function () {
      finish(null);
    }, timeoutMs);

    window.addEventListener("message", onMessage);
    // Object.assign copies extraFields (e.g. the chosen track) into the message.
    const message = Object.assign({ type: requestType, requestId: requestId, videoId: videoId }, extraFields);
    window.postMessage(message, "*");
  });
}

async function fetchBrowserTranscript(videoId) {
  const tracksAnswer = await requestFromBridge(CAPTION_REQUEST_TYPE, CAPTION_RESPONSE_TYPE, videoId, {}, TRACKS_TIMEOUT_MS);
  if (tracksAnswer === null || !tracksAnswer.ok || !Array.isArray(tracksAnswer.tracks)) {
    return null;
  }
  const selectedTrack = selectCaptionTrack(tracksAnswer.tracks);
  if (selectedTrack === null) {
    // Video has no captions at all.
    return null;
  }

  // Only plain fields go through postMessage; the bridge needs nothing else to pick the track.
  const trackFields = { languageCode: selectedTrack.languageCode, kind: selectedTrack.kind || "" };
  const answer = await requestFromBridge(TRANSCRIPT_REQUEST_TYPE, TRANSCRIPT_RESPONSE_TYPE, videoId, { track: trackFields }, TRANSCRIPT_TIMEOUT_MS);
  if (answer === null || !answer.ok) {
    console.warn("[Sponsor Skip] Browser transcript failed for " + videoId, answer);
    return null;
  }

  const snippets = parseTranscriptPayload(answer.payload);
  // If the user already had captions on, the player loaded *their* track, so prefer
  // the language the bridge saw over the one we asked for.
  const language = shortLanguageCode(answer.language) || shortLanguageCode(selectedTrack.languageCode);
  if (snippets.length === 0 || !language) {
    console.warn("[Sponsor Skip] Browser transcript for " + videoId + " was empty (" + answer.source + ")");
    return null;
  }
  const chapters = Array.isArray(tracksAnswer.chapters) ? tracksAnswer.chapters : [];
  const videoDuration = typeof tracksAnswer.videoDuration === "number" ? tracksAnswer.videoDuration : null;
  return {
    language: language,
    snippets: snippets,
    source: answer.source,
    chapters: chapters,
    videoDuration: videoDuration,
  };
}

async function loadSegments(videoId) {
  currentVideoId = videoId;
  currentSegments = [];
  activeSegment = null;
  hideButton();
  syncButtonDataset([], null);
  reportTabStatus(videoId, "loading", null, []);

  if (isLiveStream()) {
    reportTabStatus(videoId, "livestream", null, []);
    return;
  }

  const browserTranscript = await fetchBrowserTranscript(videoId);
  // The user may have clicked to another video while we were waiting.
  if (videoId !== currentVideoId) {
    return;
  }

  if (browserTranscript !== null) {
    const postResponse = await sendMessageAsync({
      type: "detectSegmentsFromTranscript",
      videoId: videoId,
      language: browserTranscript.language,
      snippets: browserTranscript.snippets,
      chapters: browserTranscript.chapters || [],
      videoDuration: browserTranscript.videoDuration || null,
    });
    if (videoId !== currentVideoId) {
      return;
    }
    if (postResponse && postResponse.ok) {
      if (postResponse.unsupportedLanguage === "de") {
        currentSegments = [];
        syncButtonDataset([], browserTranscript.source);
        reportTabStatus(videoId, "de_unsupported", null, []);
        return;
      }
      currentSegments = postResponse.segments;
      syncButtonDataset(currentSegments, browserTranscript.source);
      reportTabStatus(videoId, "ready", postResponse.method, currentSegments);
      return;
    }
    console.warn("[Sponsor Skip] Transcript detection failed for " + videoId + ", falling back to GET", postResponse);
  }

  const fallbackResponse = await sendMessageAsync({ type: "getSegments", videoId: videoId });
  if (videoId !== currentVideoId) {
    return;
  }
  if (!fallbackResponse || !fallbackResponse.ok) {
    reportTabStatus(videoId, browserTranscript === null ? "no_captions" : "error", null, []);
    return;
  }
  currentSegments = fallbackResponse.segments;
  syncButtonDataset(currentSegments, browserTranscript ? browserTranscript.source : "backend");
  reportTabStatus(videoId, "ready", fallbackResponse.method, currentSegments);
}

function setUp() {
  if (!extensionEnabled) {
    currentVideoId = null;
    currentSegments = [];
    activeSegment = null;
    hideButton();
    return;
  }

  if (window.location.pathname.startsWith("/shorts/")) {
    currentVideoId = null;
    currentSegments = [];
    activeSegment = null;
    hideButton();
    reportTabStatus(null, "shorts", null, []);
    return;
  }

  const videoId = getCurrentVideoId();
  if (videoId === null) {
    // Not a watch page (e.g. home page or search results).
    currentVideoId = null;
    currentSegments = [];
    activeSegment = null;
    hideButton();
    return;
  }

  if (videoId !== currentVideoId) {
    loadSegments(videoId);
  }

  const player = document.querySelector("#movie_player");
  const video = document.querySelector("video.html5-main-video");
  if (player === null || video === null) {
    // Player not rendered yet; the next "yt-navigate-finish" will try again.
    return;
  }

  if (videoWithListener === video) {
    // Re-attach if YouTube rebuilt #movie_player children while keeping the same <video>.
    if (skipButton !== null && !skipButton.isConnected) {
      player.appendChild(skipButton);
    }
    return;
  }

  // If YouTube ever swaps in a new <video> element, drop the old button
  // so we never end up with two buttons.
  if (skipButton !== null) {
    skipButton.remove();
  }

  skipButton = createSkipButton(player, video);
  // "timeupdate" fires about 4 times per second while the video plays.
  video.addEventListener("timeupdate", onTimeUpdate);
  videoWithListener = video;
}

if (chrome.storage && chrome.storage.onChanged) {
  chrome.storage.onChanged.addListener(function (changes, areaName) {
    if (areaName === "local" && changes.enabled) {
      extensionEnabled = changes.enabled.newValue !== false;
      setUp();
    }
  });
}

// YouTube is a single-page app: clicking a video does not reload the page.
// "yt-navigate-finish" is YouTube's own event that fires after each navigation.
document.addEventListener("yt-navigate-finish", setUp);

if (chrome.storage && chrome.storage.local) {
  chrome.storage.local.get({ enabled: true }, function (stored) {
    extensionEnabled = stored.enabled !== false;
    setUp();
  });
} else {
  setUp();
}
