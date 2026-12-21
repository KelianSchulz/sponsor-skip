// Background service worker: runs in-browser sponsor detection (or talks to the
// local dev backend when USE_LOCAL_BACKEND is enabled) and caches results in
// chrome.storage.local.
importScripts("detector.js");

const BACKEND_URL = "http://localhost:8000";
const DETECTION_METHOD = "auto";
// Set to true in the dev build to use the local FastAPI backend first and fall
// back to in-browser detection; the store build sets this to false.
const USE_LOCAL_BACKEND = true;
const CACHE_PREFIX = "segcache:";
const MAX_CACHED_VIDEOS = 200;

const MODEL_PATH_BY_LANGUAGE = {
  en: "models/ml-v9.json",
  de: "models/ml-de-v8.json",
};

const mlModelPromises = {};
const tabStatusById = new Map();

async function getMlModel(language) {
  const langKey = language === "de" ? "de" : "en";
  const modelPath = MODEL_PATH_BY_LANGUAGE[langKey];
  if (!modelPath) {
    return null;
  }
  if (!mlModelPromises[langKey]) {
    mlModelPromises[langKey] = fetch(chrome.runtime.getURL(modelPath))
      .then(function (response) {
        if (!response.ok) {
          throw new Error("Failed to load " + modelPath + ": " + response.status);
        }
        return response.json();
      })
      .catch(function (error) {
        console.warn("[Sponsor Skip] Could not load " + modelPath + ", using keyword fallback", error);
        mlModelPromises[langKey] = null;
        return null;
      });
  }
  return mlModelPromises[langKey];
}

function expectedLocalMethod(language) {
  const chosen = selectMethodForLanguage(language);
  if (chosen === "ml") {
    return ML_DEFAULT_METHOD_NAME;
  }
  if (chosen === "ml_de") {
    return ML_DE_DEFAULT_METHOD_NAME;
  }
  if (chosen === "unsupported_de") {
    return "unsupported_de";
  }
  return KEYWORD_METHOD_NAME;
}

async function getCachedResult(videoId, language) {
  if (!chrome.storage || !chrome.storage.local) {
    return null;
  }
  const key = CACHE_PREFIX + videoId;
  const stored = await chrome.storage.local.get(key);
  const entry = stored[key];
  if (!entry || !Array.isArray(entry.segments)) {
    return null;
  }
  if (language && entry.method !== expectedLocalMethod(language)) {
    return null;
  }
  return entry;
}

async function setCachedResult(videoId, method, language, segments) {
  if (!chrome.storage || !chrome.storage.local) {
    return;
  }
  const key = CACHE_PREFIX + videoId;
  await chrome.storage.local.set({
    [key]: {
      method: method,
      language: language || null,
      segments: segments,
      cachedAt: Date.now(),
    },
  });

  // Prune oldest cache entries if we exceed MAX_CACHED_VIDEOS.
  const all = await chrome.storage.local.get(null);
  const cacheEntries = [];
  for (const [k, v] of Object.entries(all)) {
    if (k.startsWith(CACHE_PREFIX)) {
      cacheEntries.push({ key: k, cachedAt: (v && v.cachedAt) || 0 });
    }
  }
  if (cacheEntries.length > MAX_CACHED_VIDEOS) {
    cacheEntries.sort(function (a, b) {
      return a.cachedAt - b.cachedAt;
    });
    const toRemove = cacheEntries.slice(0, cacheEntries.length - MAX_CACHED_VIDEOS).map(function (e) {
      return e.key;
    });
    await chrome.storage.local.remove(toRemove);
  }
}

async function detectLocally(videoId, language, snippets, options) {
  const chosen = selectMethodForLanguage(language);
  if (chosen === "unsupported_de") {
    return { method: null, segments: [], cached: false, unsupportedLanguage: "de" };
  }

  const cached = await getCachedResult(videoId, language);
  if (cached !== null) {
    return { method: cached.method, segments: cached.segments, cached: true };
  }

  const models = {};
  if (chosen === "ml") {
    models.en = await getMlModel("en");
  } else if (chosen === "ml_de") {
    models.de = await getMlModel("de");
  }
  const result = detectSegmentsLocal(snippets, language, models, options);
  if (result.unsupportedLanguage) {
    return { method: null, segments: [], cached: false, unsupportedLanguage: result.unsupportedLanguage };
  }
  await setCachedResult(videoId, result.method, language, result.segments);
  return { method: result.method, segments: result.segments, cached: false };
}

async function fetchSegmentsFromBackend(videoId) {
  const url = BACKEND_URL + "/segments/" + encodeURIComponent(videoId) + "?method=" + DETECTION_METHOD;
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error("Backend answered with status " + response.status);
  }
  const data = await response.json();
  return { method: data.method, segments: data.segments };
}

async function postTranscriptToBackend(videoId, language, snippets, options) {
  const opts = options || {};
  const url = BACKEND_URL + "/segments?method=" + DETECTION_METHOD;
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      video_id: videoId,
      language: language,
      snippets: snippets,
      chapters: Array.isArray(opts.chapters) ? opts.chapters : [],
      video_duration: typeof opts.videoDuration === "number" ? opts.videoDuration : null,
    }),
  });
  if (!response.ok) {
    throw new Error("Backend answered with status " + response.status);
  }
  const data = await response.json();
  return { method: data.method, segments: data.segments };
}

chrome.runtime.onMessage.addListener(function (message, sender, sendResponse) {
  if (message.type === "setTabStatus" && sender.tab && sender.tab.id !== undefined) {
    tabStatusById.set(sender.tab.id, {
      videoId: message.videoId || null,
      status: message.status,
      method: message.method || null,
      segments: Array.isArray(message.segments) ? message.segments : [],
    });
    sendResponse({ ok: true });
    return false;
  }

  if (message.type === "getPopupState") {
    const tabState = tabStatusById.get(message.tabId);
    if (tabState && tabState.videoId === message.videoId) {
      sendResponse({
        ok: true,
        status: tabState.status,
        method: tabState.method,
        segments: tabState.segments,
      });
      return false;
    }
    getCachedResult(message.videoId, null)
      .then(function (cached) {
        if (cached !== null) {
          sendResponse({ ok: true, status: "ready", method: cached.method, segments: cached.segments });
        } else {
          sendResponse({ ok: true, status: "loading", method: null, segments: [] });
        }
      })
      .catch(function () {
        sendResponse({ ok: false });
      });
    return true;
  }

  if (message.type === "getSegments") {
    if (!USE_LOCAL_BACKEND) {
      getCachedResult(message.videoId, null)
        .then(function (cached) {
          if (cached !== null) {
            sendResponse({ ok: true, method: cached.method, segments: cached.segments, cached: true });
          } else {
            sendResponse({ ok: false, error: "Backend disabled and no cached segments" });
          }
        })
        .catch(function (error) {
          sendResponse({ ok: false, error: String(error) });
        });
      return true;
    }

    fetchSegmentsFromBackend(message.videoId)
      .then(function (res) {
        sendResponse({ ok: true, method: res.method, segments: res.segments });
      })
      .catch(function (error) {
        sendResponse({ ok: false, error: String(error) });
      });
    return true;
  }

  if (message.type === "detectSegmentsFromTranscript") {
    const contextOptions = {
      chapters: Array.isArray(message.chapters) ? message.chapters : [],
      videoDuration: typeof message.videoDuration === "number" ? message.videoDuration : null,
    };
    const handle = USE_LOCAL_BACKEND
      ? postTranscriptToBackend(message.videoId, message.language, message.snippets, contextOptions).catch(function () {
          return detectLocally(message.videoId, message.language, message.snippets, contextOptions);
        })
      : detectLocally(message.videoId, message.language, message.snippets, contextOptions);

    handle
      .then(function (res) {
        sendResponse({
          ok: true,
          method: res.method,
          segments: res.segments,
          cached: Boolean(res.cached),
          unsupportedLanguage: res.unsupportedLanguage || null,
        });
      })
      .catch(function (error) {
        sendResponse({ ok: false, error: String(error) });
      });
    return true;
  }

  return false;
});
