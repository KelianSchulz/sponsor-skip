// Background service worker: the only part of the extension that talks to the backend.
// Content scripts run in youtube.com's context, so a fetch to localhost from there
// would be blocked by Chrome (CORS / Private Network Access). The service worker
// runs in the extension's own context and is allowed to via "host_permissions".
const BACKEND_URL = "http://localhost:8000";
// Which detector the backend should use: "auto", "ml", "embed" or "keyword".
// "auto" lets the backend pick the best detector for the transcript language.
// Change this one line to force one detector.
const DETECTION_METHOD = "auto";

async function fetchSegments(videoId) {
  // encodeURIComponent makes sure odd characters in the id cannot break the URL.
  const url = BACKEND_URL + "/segments/" + encodeURIComponent(videoId) + "?method=" + DETECTION_METHOD;
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error("Backend answered with status " + response.status);
  }
  const data = await response.json();
  return data.segments;
}

async function postTranscriptSegments(videoId, language, snippets) {
  const url = BACKEND_URL + "/segments?method=" + DETECTION_METHOD;
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      video_id: videoId,
      language: language,
      snippets: snippets,
    }),
  });
  if (!response.ok) {
    throw new Error("Backend answered with status " + response.status);
  }
  const data = await response.json();
  return data.segments;
}

chrome.runtime.onMessage.addListener(function (message, sender, sendResponse) {
  if (message.type === "getSegments") {
    fetchSegments(message.videoId)
      .then(function (segments) {
        sendResponse({ ok: true, segments: segments });
      })
      .catch(function (error) {
        sendResponse({ ok: false, error: String(error) });
      });
    // Returning true tells Chrome "I will call sendResponse later" (after the fetch).
    // Without it, the message channel would close immediately and the answer gets lost.
    return true;
  }

  if (message.type === "detectSegmentsFromTranscript") {
    postTranscriptSegments(message.videoId, message.language, message.snippets)
      .then(function (segments) {
        sendResponse({ ok: true, segments: segments });
      })
      .catch(function (error) {
        sendResponse({ ok: false, error: String(error) });
      });
    return true;
  }

  return false;
});
