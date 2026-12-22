// Safari AppleScript injection template for Sponsor Skip.
// safari/sponsor_skip_safari.py substitutes the 4 marker comments below with the
// JSON-encoded stylesheet and the unmodified Chrome extension scripts so the
// exact same detection/UI code runs inside Safari's YouTube tab.
(function () {
  "use strict";
  if (window.__SPONSOR_SKIP_SAFARI__ && window.__SPONSOR_SKIP_SAFARI__.version === 1) {
    return "ALREADY_INJECTED";
  }

  const MAX_CACHE_ENTRIES = 100;
  const MAX_STATUS_EVENTS = 25;
  const MAX_PENDING_REQUESTS = 20;
  const REQUEST_TIMEOUT_MS = 20000;
  const MOUNT_WATCHER_INTERVAL_MS = 250;
  const MOUNT_WATCHER_MAX_TICKS = 24;

  const state = {
    enabled: true,
    nextRequestId: 1,
    pendingRequests: [],
    inFlightCallbacks: new Map(),
    segmentCache: new Map(),
    statusEvents: [],
    lastStatusKey: "",
    currentTabStatus: null,
    storageListeners: [],
  };

  function injectStyles(cssText) {
    try {
      if (typeof CSSStyleSheet === "function" && document.adoptedStyleSheets) {
        const sheet = new CSSStyleSheet();
        sheet.replaceSync(cssText);
        document.adoptedStyleSheets = Array.prototype.slice.call(document.adoptedStyleSheets).concat([sheet]);
        return "adopted";
      }
    } catch (error) {
      // Fall back to a <style> element when constructable stylesheets are unavailable or blocked.
    }

    let styleEl = document.getElementById("sponsor-skip-safari-style");
    if (!styleEl) {
      styleEl = document.createElement("style");
      styleEl.id = "sponsor-skip-safari-style";
    }

    // Reuse YouTube's CSP nonce so inline <style> is permitted under strict style-src policies.
    const nonceCarrier = document.querySelector("style[nonce], script[nonce]");
    if (nonceCarrier) {
      const nonce = nonceCarrier.nonce || nonceCarrier.getAttribute("nonce");
      if (nonce) {
        styleEl.nonce = nonce;
        styleEl.setAttribute("nonce", nonce);
      }
    }

    styleEl.textContent = cssText;
    const target = document.head || document.documentElement;
    if (target && !styleEl.isConnected) {
      target.appendChild(styleEl);
    }
    return "style";
  }

  function decodeBase64Json(b64) {
    const binary = atob(String(b64 || ""));
    let jsonText = "";
    if (typeof TextDecoder === "function") {
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i += 1) {
        bytes[i] = binary.charCodeAt(i);
      }
      jsonText = new TextDecoder("utf-8").decode(bytes);
    } else {
      jsonText = decodeURIComponent(escape(binary));
    }
    return JSON.parse(jsonText);
  }

  function getCachedSegment(cacheKey) {
    if (!state.segmentCache.has(cacheKey)) {
      return null;
    }
    const cached = state.segmentCache.get(cacheKey);
    // Re-insert so Map iteration order tracks least-recently-used keys first.
    state.segmentCache.delete(cacheKey);
    state.segmentCache.set(cacheKey, cached);
    return cached;
  }

  function setCachedSegment(cacheKey, response) {
    if (state.segmentCache.has(cacheKey)) {
      state.segmentCache.delete(cacheKey);
    } else if (state.segmentCache.size >= MAX_CACHE_ENTRIES) {
      const oldestKey = state.segmentCache.keys().next().value;
      state.segmentCache.delete(oldestKey);
    }
    state.segmentCache.set(cacheKey, response);
  }

  function ensurePlayerMounted() {
    if (
      window.location.pathname === "/watch" &&
      state.enabled &&
      document.querySelector("#movie_player") &&
      document.querySelector("video.html5-main-video") &&
      !document.querySelector("#movie_player .sponsor-skip-button")
    ) {
      document.dispatchEvent(new Event("yt-navigate-finish"));
    }
  }

  function poll() {
    ensurePlayerMounted();
    if (state.pendingRequests.length === 0 && state.statusEvents.length === 0) {
      return "IDLE";
    }
    const reqs = state.pendingRequests.splice(0, state.pendingRequests.length);
    const evs = state.statusEvents.splice(0, state.statusEvents.length);
    return JSON.stringify({ requests: reqs, events: evs });
  }

  function removePendingRequest(targetRequestId) {
    for (let i = state.pendingRequests.length - 1; i >= 0; i -= 1) {
      if (state.pendingRequests[i] && state.pendingRequests[i].requestId === targetRequestId) {
        state.pendingRequests.splice(i, 1);
      }
    }
  }

  function deliver(base64Payload) {
    const payload = decodeBase64Json(base64Payload);
    const deliveries = payload && Array.isArray(payload.deliveries) ? payload.deliveries : [];
    let deliveredCount = 0;

    for (const item of deliveries) {
      if (!item || typeof item !== "object") {
        continue;
      }
      const requestId = item.requestId;
      const cacheKey = item.cacheKey;
      const response = item.response;

      removePendingRequest(requestId);

      if (response && response.ok && cacheKey) {
        setCachedSegment(cacheKey, response);
      }

      const entry = state.inFlightCallbacks.get(requestId);
      if (!entry) {
        continue;
      }
      clearTimeout(entry.timer);
      state.inFlightCallbacks.delete(requestId);
      deliveredCount += 1;
      try {
        entry.callback(response);
      } catch (error) {
        // Isolate callback failures so remaining deliveries in the batch still complete.
      }
    }

    return "DELIVERED:" + deliveredCount;
  }

  function setEnabled(flag) {
    state.enabled = Boolean(flag);
    const changes = { enabled: { newValue: state.enabled } };
    for (const listener of state.storageListeners) {
      try {
        listener(changes, "local");
      } catch (error) {
        // Isolate listener failures so every registered listener is notified.
      }
    }
    return state.enabled;
  }

  function queueCompanionRequest(cacheKey, requestBody, callback) {
    const cb = typeof callback === "function" ? callback : function () {};
    const cached = getCachedSegment(cacheKey);
    if (cached !== null) {
      setTimeout(function () {
        chromeShim.runtime.lastError = null;
        cb(cached);
      }, 0);
      return;
    }

    const requestId = state.nextRequestId;
    state.nextRequestId += 1;

    const timer = setTimeout(function () {
      removePendingRequest(requestId);
      const entry = state.inFlightCallbacks.get(requestId);
      if (!entry) {
        return;
      }
      state.inFlightCallbacks.delete(requestId);
      chromeShim.runtime.lastError = null;
      entry.callback({ ok: false, error: "Safari companion timeout" });
    }, REQUEST_TIMEOUT_MS);

    state.inFlightCallbacks.set(requestId, { callback: cb, timer: timer });
    const queued = Object.assign({ requestId: requestId, cacheKey: cacheKey }, requestBody);
    state.pendingRequests.push(queued);
    while (state.pendingRequests.length > MAX_PENDING_REQUESTS) {
      const dropped = state.pendingRequests.shift();
      if (!dropped || dropped.requestId === undefined) {
        continue;
      }
      const droppedEntry = state.inFlightCallbacks.get(dropped.requestId);
      if (!droppedEntry) {
        continue;
      }
      clearTimeout(droppedEntry.timer);
      state.inFlightCallbacks.delete(dropped.requestId);
      setTimeout(function () {
        chromeShim.runtime.lastError = null;
        try {
          droppedEntry.callback({ ok: false, error: "Safari companion queue overflow" });
        } catch (error) {
          // Isolate callback failures during queue eviction.
        }
      }, 0);
    }
  }

  // Lexical chrome shim passed only to the embedded extension IIFE below;
  // window.chrome is intentionally never assigned so YouTube does not detect Chrome APIs on Safari.
  const chromeShim = {
    runtime: {
      lastError: null,
      sendMessage: function (message, callback) {
        chromeShim.runtime.lastError = null;
        if (!message || typeof message !== "object") {
          if (typeof callback === "function") {
            setTimeout(function () {
              callback({ ok: false, error: "Invalid message" });
            }, 0);
          }
          return;
        }

        if (message.type === "setTabStatus") {
          const segments = Array.isArray(message.segments) ? message.segments : [];
          const statusSnapshot = {
            videoId: message.videoId || null,
            status: message.status || "",
            method: message.method || null,
            segments: segments,
          };
          state.currentTabStatus = statusSnapshot;

          const statusKey = [
            message.videoId || "",
            message.status || "",
            message.method || "",
            segments.length,
          ].join("|");

          if (statusKey !== state.lastStatusKey) {
            state.lastStatusKey = statusKey;
            state.statusEvents.push(statusSnapshot);
            if (state.statusEvents.length > MAX_STATUS_EVENTS) {
              state.statusEvents.shift();
            }
          }

          if (typeof callback === "function") {
            setTimeout(function () {
              callback({ ok: true });
            }, 0);
          }
          return;
        }

        if (message.type === "detectSegmentsFromTranscript") {
          const cacheKey = "tx:" + String(message.videoId || "") + ":" + String(message.language || "");
          queueCompanionRequest(
            cacheKey,
            {
              type: "detectSegmentsFromTranscript",
              videoId: message.videoId,
              language: message.language || "",
              snippets: Array.isArray(message.snippets) ? message.snippets : [],
              chapters: Array.isArray(message.chapters) ? message.chapters : [],
              videoDuration: typeof message.videoDuration === "number" ? message.videoDuration : null,
            },
            callback
          );
          return;
        }

        if (message.type === "getSegments") {
          const cacheKey = "id:" + String(message.videoId || "");
          queueCompanionRequest(
            cacheKey,
            {
              type: "getSegments",
              videoId: message.videoId,
            },
            callback
          );
          return;
        }

        if (typeof callback === "function") {
          setTimeout(function () {
            callback({ ok: false, error: "Unsupported message type: " + String(message.type || "") });
          }, 0);
        }
      },
    },
    storage: {
      local: {
        get: function (defaults, cb) {
          const callback = typeof defaults === "function" ? defaults : cb;
          const result = { enabled: state.enabled };
          if (typeof callback === "function") {
            callback(result);
          }
          return Promise.resolve(result);
        },
        set: function (items, cb) {
          if (items && Object.prototype.hasOwnProperty.call(items, "enabled")) {
            setEnabled(items.enabled);
          }
          if (typeof cb === "function") {
            cb();
          }
          return Promise.resolve();
        },
      },
      onChanged: {
        addListener: function (fn) {
          if (typeof fn === "function") {
            state.storageListeners.push(fn);
          }
        },
      },
    },
  };

  const cssText = /*__SAFARI_SHIM_CSS_JSON__*/;
  const cssMethod = injectStyles(cssText);

  window.__SPONSOR_SKIP_SAFARI__ = Object.freeze({
    version: 1,
    poll: poll,
    deliver: deliver,
    setEnabled: setEnabled,
    getStatus: function () {
      return state.currentTabStatus;
    },
    isEnabled: function () {
      return state.enabled;
    },
    getCssMethod: function () {
      return cssMethod;
    },
  });

  (function (chrome) {
    /*__SAFARI_SHIM_TRANSCRIPT_JS__*/
    /*__SAFARI_SHIM_PAGE_BRIDGE_JS__*/
    /*__SAFARI_SHIM_CONTENT_JS__*/
  })(chromeShim);

  // YouTube may finish rendering #movie_player after injection on initial page load.
  let mountTicks = 0;
  const mountWatcher = setInterval(function () {
    mountTicks += 1;
    ensurePlayerMounted();
    if (document.querySelector("#movie_player .sponsor-skip-button") || mountTicks >= MOUNT_WATCHER_MAX_TICKS) {
      clearInterval(mountWatcher);
    }
  }, MOUNT_WATCHER_INTERVAL_MS);

  return "INJECTED";
})();
