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

function getCurrentVideoId() {
  // URLSearchParams parses the "?v=...&t=..." part of the URL for us.
  const params = new URLSearchParams(window.location.search);
  return params.get("v");
}

function showButton(remainingSeconds) {
  if (skipButton === null) {
    return;
  }
  if (skipDurationLabel !== null) {
    const nextLabel = Math.max(1, Math.round(remainingSeconds)) + "s";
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
const CAPTION_BRIDGE_TIMEOUT_MS = 2000;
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

function requestCaptionTracks(videoId) {
  return new Promise(function (resolve) {
    const requestId = nextBridgeRequestId++;
    let settled = false;

    function finish(tracks) {
      if (settled) {
        return;
      }
      settled = true;
      clearTimeout(timer);
      window.removeEventListener("message", onMessage);
      resolve(tracks);
    }

    function onMessage(event) {
      if (event.source !== window || !event.data || event.data.type !== CAPTION_RESPONSE_TYPE) {
        return;
      }
      if (event.data.requestId !== requestId || event.data.videoId !== videoId) {
        return;
      }
      finish(event.data.ok && Array.isArray(event.data.tracks) ? event.data.tracks : null);
    }

    const timer = setTimeout(function () {
      finish(null);
    }, CAPTION_BRIDGE_TIMEOUT_MS);

    window.addEventListener("message", onMessage);
    window.postMessage({ type: CAPTION_REQUEST_TYPE, requestId: requestId, videoId: videoId }, "*");
  });
}

async function fetchAndParseCaptionUrl(url) {
  try {
    const response = await fetch(url, { credentials: "include" });
    if (!response.ok) {
      return [];
    }
    const payload = await response.text();
    if (!payload) {
      return [];
    }
    return parseTranscriptPayload(payload);
  } catch (error) {
    return [];
  }
}

async function fetchBrowserTranscript(videoId) {
  const tracks = await requestCaptionTracks(videoId);
  if (!tracks || tracks.length === 0) {
    return null;
  }

  const selectedTrack = selectCaptionTrack(tracks);
  if (selectedTrack === null) {
    return null;
  }

  const json3Url = buildCaptionUrl(selectedTrack.baseUrl, "json3");
  let snippets = await fetchAndParseCaptionUrl(json3Url);
  if (snippets.length === 0 && json3Url !== selectedTrack.baseUrl) {
    snippets = await fetchAndParseCaptionUrl(selectedTrack.baseUrl);
  }
  if (snippets.length === 0) {
    return null;
  }

  const language = shortLanguageCode(selectedTrack.languageCode);
  if (!language) {
    return null;
  }
  return { language: language, snippets: snippets };
}

async function loadSegments(videoId) {
  currentVideoId = videoId;
  currentSegments = [];
  activeSegment = null;
  hideButton();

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
    });
    if (videoId !== currentVideoId) {
      return;
    }
    if (postResponse && postResponse.ok) {
      currentSegments = postResponse.segments;
      return;
    }
    console.warn("[Sponsor Skip] POST /segments failed for " + videoId + ", falling back to GET", postResponse);
  }

  const fallbackResponse = await sendMessageAsync({ type: "getSegments", videoId: videoId });
  if (videoId !== currentVideoId) {
    return;
  }
  if (!fallbackResponse || !fallbackResponse.ok) {
    console.warn("[Sponsor Skip] Could not load segments for " + videoId, fallbackResponse);
    return;
  }
  currentSegments = fallbackResponse.segments;
}

function setUp() {
  const videoId = getCurrentVideoId();
  if (videoId === null) {
    // Not a watch page (e.g. home page or search results).
    currentVideoId = null;
    currentSegments = [];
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

// YouTube is a single-page app: clicking a video does not reload the page.
// "yt-navigate-finish" is YouTube's own event that fires after each navigation.
document.addEventListener("yt-navigate-finish", setUp);
setUp();
