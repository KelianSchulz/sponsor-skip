const test = require("node:test");
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT_DIR = path.resolve(__dirname, "..", "..");
const COMPANION_SCRIPT = path.join(ROOT_DIR, "tools", "safari_companion.py");
const VIDEO_ID = "Wtg_dseSNeU";

const SAMPLE_SRV3_XML = [
  '<?xml version="1.0" encoding="utf-8" ?><timedtext format="3"><body>',
  '<p t="0" d="3500">Welcome back to the channel today.</p>',
  '<p t="26000" d="4000">This video is sponsored by NordVPN.</p>',
  '<p t="35000" d="4000">Click the link in the description for a discount.</p>',
  '<p t="78000" d="4000">Now back to the rest of the video.</p>',
  "</body></timedtext>",
].join("");

function loadAssembledSafariBundle() {
  return execFileSync("python3", [COMPANION_SCRIPT, "--print-bundle"], {
    cwd: ROOT_DIR,
    encoding: "utf8",
    maxBuffer: 2 * 1024 * 1024,
  });
}

function createClassList(initialClasses) {
  const classes = new Set(initialClasses || []);
  return {
    add: function () {
      for (const cls of arguments) {
        if (cls) {
          classes.add(cls);
        }
      }
    },
    remove: function () {
      for (const cls of arguments) {
        classes.delete(cls);
      }
    },
    contains: function (cls) {
      return classes.has(cls);
    },
    toString: function () {
      return Array.from(classes).join(" ");
    },
  };
}

function createMockElement(tagName, ownerDocument, opts) {
  const options = opts || {};
  const attrs = new Map();
  const listeners = new Map();
  const children = [];
  let classList = createClassList(options.classes || []);

  const el = {
    tagName: tagName.toUpperCase(),
    id: options.id || "",
    type: "",
    textContent: "",
    nonce: options.nonce || "",
    tabIndex: 0,
    currentTime: 0,
    dataset: {},
    parentNode: null,
    children: children,
    get isConnected() {
      let cursor = el;
      while (cursor) {
        if (cursor === ownerDocument.documentElement || cursor === ownerDocument.head || cursor === ownerDocument.body) {
          return true;
        }
        cursor = cursor.parentNode;
      }
      return false;
    },
    get classList() {
      return classList;
    },
    get className() {
      return classList.toString();
    },
    set className(value) {
      const tokens = String(value || "")
        .split(/\s+/)
        .filter(Boolean);
      classList = createClassList(tokens);
    },
    setAttribute: function (name, value) {
      attrs.set(name, String(value));
      if (name === "id") {
        el.id = String(value);
      } else if (name === "nonce") {
        el.nonce = String(value);
      } else if (name === "tabindex") {
        el.tabIndex = Number(value);
      }
    },
    getAttribute: function (name) {
      if (name === "nonce" && el.nonce) {
        return el.nonce;
      }
      return attrs.has(name) ? attrs.get(name) : null;
    },
    removeAttribute: function (name) {
      attrs.delete(name);
    },
    hasAttribute: function (name) {
      return attrs.has(name);
    },
    appendChild: function (child) {
      if (child.parentNode && child.parentNode !== el) {
        const prevChildren = child.parentNode.children;
        const prevIdx = prevChildren.indexOf(child);
        if (prevIdx !== -1) {
          prevChildren.splice(prevIdx, 1);
        }
      }
      child.parentNode = el;
      if (children.indexOf(child) === -1) {
        children.push(child);
      }
      return child;
    },
    remove: function () {
      if (!el.parentNode) {
        return;
      }
      const siblings = el.parentNode.children;
      const idx = siblings.indexOf(el);
      if (idx !== -1) {
        siblings.splice(idx, 1);
      }
      el.parentNode = null;
    },
    addEventListener: function (type, fn) {
      if (!listeners.has(type)) {
        listeners.set(type, []);
      }
      listeners.get(type).push(fn);
    },
    removeEventListener: function (type, fn) {
      const list = listeners.get(type);
      if (!list) {
        return;
      }
      const idx = list.indexOf(fn);
      if (idx !== -1) {
        list.splice(idx, 1);
      }
    },
    dispatchEvent: function (eventObj) {
      const evt = eventObj || { type: "" };
      if (!evt.target) {
        evt.target = el;
      }
      if (typeof evt.stopPropagation !== "function") {
        evt.stopPropagation = function () {};
      }
      const list = listeners.get(evt.type) ? listeners.get(evt.type).slice() : [];
      for (const fn of list) {
        fn.call(el, evt);
      }
      return true;
    },
    click: function () {
      el.dispatchEvent({ type: "click", target: el, stopPropagation: function () {} });
    },
    blur: function () {
      if (ownerDocument.activeElement === el) {
        ownerDocument.activeElement = null;
      }
    },
    querySelector: function (selector) {
      return ownerDocument._matchInSubtree(el, selector);
    },
  };

  if (options.nonce) {
    attrs.set("nonce", options.nonce);
  }
  return el;
}

function matchesSimpleSelector(el, selector) {
  if (!el || !selector) {
    return false;
  }
  if (selector === "#movie_player") {
    return el.id === "movie_player";
  }
  if (selector === "video.html5-main-video") {
    return el.tagName === "VIDEO" && el.classList.contains("html5-main-video");
  }
  if (selector === ".sponsor-skip-button") {
    return el.classList.contains("sponsor-skip-button");
  }
  if (selector === ".sponsor-skip-duration") {
    return el.classList.contains("sponsor-skip-duration");
  }
  if (selector === ".ytp-live-badge") {
    return el.classList.contains("ytp-live-badge");
  }
  if (selector === "ytd-watch-flexy") {
    return el.tagName === "YTD-WATCH-FLEXY";
  }
  if (selector === "style[nonce], script[nonce]") {
    return (el.tagName === "STYLE" || el.tagName === "SCRIPT") && Boolean(el.nonce || el.getAttribute("nonce"));
  }
  return false;
}

function findInSubtree(root, selector, includeRoot) {
  if (includeRoot && matchesSimpleSelector(root, selector)) {
    return root;
  }
  for (const child of root.children || []) {
    const found = findInSubtree(child, selector, true);
    if (found) {
      return found;
    }
  }
  return null;
}

function createSafariSandbox(options) {
  const opts = options || {};
  const useAdoptedStyleSheets = opts.useAdoptedStyleSheets !== false;
  const activeIntervals = new Set();
  const activeTimeouts = new Set();
  const docListeners = new Map();
  const winListeners = new Map();

  const document = {
    readyState: "complete",
    activeElement: null,
    adoptedStyleSheets: useAdoptedStyleSheets ? [] : undefined,
    documentElement: null,
    head: null,
    body: null,
    _matchInSubtree: function (root, selector) {
      if (selector === "#movie_player .sponsor-skip-button") {
        const player = findInSubtree(document.documentElement, "#movie_player", true);
        return player ? findInSubtree(player, ".sponsor-skip-button", false) : null;
      }
      return findInSubtree(root, selector, false);
    },
    createElement: function (tagName) {
      return createMockElement(tagName, document);
    },
    createElementNS: function (_ns, tagName) {
      return createMockElement(tagName, document);
    },
    getElementById: function (id) {
      function walk(node) {
        if (node.id === id) {
          return node;
        }
        for (const child of node.children || []) {
          const hit = walk(child);
          if (hit) {
            return hit;
          }
        }
        return null;
      }
      return walk(document.documentElement);
    },
    querySelector: function (selector) {
      if (selector === "#movie_player .sponsor-skip-button") {
        const player = document.querySelector("#movie_player");
        return player ? findInSubtree(player, ".sponsor-skip-button", false) : null;
      }
      return findInSubtree(document.documentElement, selector, true);
    },
    addEventListener: function (type, fn) {
      if (!docListeners.has(type)) {
        docListeners.set(type, []);
      }
      docListeners.get(type).push(fn);
    },
    removeEventListener: function (type, fn) {
      const list = docListeners.get(type);
      if (!list) {
        return;
      }
      const idx = list.indexOf(fn);
      if (idx !== -1) {
        list.splice(idx, 1);
      }
    },
    dispatchEvent: function (evt) {
      const list = docListeners.get(evt.type) ? docListeners.get(evt.type).slice() : [];
      for (const fn of list) {
        fn.call(document, evt);
      }
      return true;
    },
  };

  document.documentElement = createMockElement("html", document);
  document.head = createMockElement("head", document);
  document.body = createMockElement("body", document);
  document.documentElement.appendChild(document.head);
  document.documentElement.appendChild(document.body);

  if (opts.cspNonce) {
    const nonceScript = createMockElement("script", document, { nonce: opts.cspNonce });
    document.head.appendChild(nonceScript);
  }

  const player = createMockElement("div", document, { id: "movie_player" });
  const video = createMockElement("video", document, { classes: ["html5-main-video"] });
  player.appendChild(video);
  document.body.appendChild(player);

  const storageMap = new Map();
  const localStorage = {
    get length() {
      return storageMap.size;
    },
    key: function (index) {
      return Array.from(storageMap.keys())[index] || null;
    },
    getItem: function (key) {
      return storageMap.has(key) ? storageMap.get(key) : null;
    },
    setItem: function (key, value) {
      storageMap.set(String(key), String(value));
    },
    removeItem: function (key) {
      storageMap.delete(String(key));
    },
  };

  const trackUrl = "https://www.youtube.com/api/timedtext?v=" + VIDEO_ID + "&lang=en&fmt=srv3";
  const captionTracks = [{ baseUrl: trackUrl, languageCode: "en", kind: "asr" }];

  function MockResponse(status, bodyText) {
    this.status = status;
    this.ok = status >= 200 && status < 300;
    this._bodyText = bodyText;
  }
  MockResponse.prototype.text = async function () {
    return this._bodyText;
  };
  MockResponse.prototype.json = async function () {
    return JSON.parse(this._bodyText);
  };
  MockResponse.prototype.clone = function () {
    return new MockResponse(this.status, this._bodyText);
  };

  async function mockFetch(input) {
    const url = typeof input === "string" ? input : input && input.url ? input.url : "";
    if (url.indexOf("/youtubei/v1/player") !== -1) {
      return new MockResponse(
        200,
        JSON.stringify({
          captions: {
            playerCaptionsTracklistRenderer: {
              captionTracks: captionTracks,
            },
          },
        })
      );
    }
    if (url.indexOf("/api/timedtext") !== -1) {
      return new MockResponse(200, SAMPLE_SRV3_XML);
    }
    return new MockResponse(404, "");
  }

  function MockXMLHttpRequest() {}
  MockXMLHttpRequest.prototype.open = function () {};
  MockXMLHttpRequest.prototype.send = function () {};
  MockXMLHttpRequest.prototype.addEventListener = function () {};

  function MockEvent(type) {
    this.type = type;
  }
  MockEvent.prototype.stopPropagation = function () {};

  function MockCustomEvent(type, init) {
    this.type = type;
    this.detail = init && init.detail !== undefined ? init.detail : null;
  }

  function MockCSSStyleSheet() {
    this.cssText = "";
  }
  MockCSSStyleSheet.prototype.replaceSync = function (text) {
    this.cssText = String(text || "");
  };

  const windowObj = {
    location: new URL("https://www.youtube.com/watch?v=" + VIDEO_ID),
    document: document,
    localStorage: localStorage,
    fetch: mockFetch,
    XMLHttpRequest: MockXMLHttpRequest,
    ytInitialPlayerResponse: {
      videoDetails: {
        videoId: VIDEO_ID,
        lengthSeconds: "180",
        shortDescription: "",
      },
      captions: {
        playerCaptionsTracklistRenderer: {
          captionTracks: captionTracks,
        },
      },
    },
    ytInitialData: null,
    ytcfg: {
      get: function (key) {
        if (key === "INNERTUBE_API_KEY") {
          return "test-innertube-key";
        }
        return null;
      },
    },
    addEventListener: function (type, fn) {
      if (!winListeners.has(type)) {
        winListeners.set(type, []);
      }
      winListeners.get(type).push(fn);
    },
    removeEventListener: function (type, fn) {
      const list = winListeners.get(type);
      if (!list) {
        return;
      }
      const idx = list.indexOf(fn);
      if (idx !== -1) {
        list.splice(idx, 1);
      }
    },
    postMessage: function (data) {
      // Deliver asynchronously like a real browser message event.
      const timer = setTimeout(function () {
        activeTimeouts.delete(timer);
        const list = winListeners.get("message") ? winListeners.get("message").slice() : [];
        for (const fn of list) {
          fn({ source: windowObj, data: data });
        }
      }, 0);
      activeTimeouts.add(timer);
    },
  };

  function trackedSetTimeout(fn, ms) {
    const id = setTimeout(function () {
      activeTimeouts.delete(id);
      fn();
    }, ms);
    activeTimeouts.add(id);
    return id;
  }

  function trackedClearTimeout(id) {
    activeTimeouts.delete(id);
    clearTimeout(id);
  }

  function trackedSetInterval(fn, ms) {
    const id = setInterval(fn, ms);
    activeIntervals.add(id);
    return id;
  }

  function trackedClearInterval(id) {
    activeIntervals.delete(id);
    clearInterval(id);
  }

  const sandbox = {
    window: windowObj,
    document: document,
    fetch: mockFetch,
    XMLHttpRequest: MockXMLHttpRequest,
    Event: MockEvent,
    CustomEvent: MockCustomEvent,
    URL: URL,
    URLSearchParams: URLSearchParams,
    TextDecoder: TextDecoder,
    atob: function (str) {
      return Buffer.from(String(str), "base64").toString("binary");
    },
    console: {
      log: function () {},
      warn: function () {},
      error: function () {},
    },
    setTimeout: trackedSetTimeout,
    clearTimeout: trackedClearTimeout,
    setInterval: trackedSetInterval,
    clearInterval: trackedClearInterval,
  };

  if (useAdoptedStyleSheets) {
    sandbox.CSSStyleSheet = MockCSSStyleSheet;
  }

  const context = vm.createContext(sandbox);

  function cleanup() {
    for (const id of activeIntervals) {
      clearInterval(id);
    }
    activeIntervals.clear();
    for (const id of activeTimeouts) {
      clearTimeout(id);
    }
    activeTimeouts.clear();
  }

  return {
    sandbox: sandbox,
    context: context,
    player: player,
    video: video,
    cleanup: cleanup,
  };
}

async function waitUntil(predicate, timeoutMs) {
  const deadline = Date.now() + (timeoutMs || 2000);
  while (Date.now() < deadline) {
    const value = predicate();
    if (value) {
      return value;
    }
    await new Promise(function (resolve) {
      setTimeout(resolve, 10);
    });
  }
  return null;
}

test("assembled Safari bundle runs end-to-end without window.chrome, handles poll/deliver/click/disable", async () => {
  const bundleJs = loadAssembledSafariBundle();
  const env = createSafariSandbox({ useAdoptedStyleSheets: true });

  try {
    const firstResult = vm.runInContext(bundleJs, env.context);
    assert.equal(firstResult, "INJECTED");

    // 1. Safari is never disguised as Chrome.
    assert.equal(env.sandbox.window.chrome, undefined);

    // 2. Re-injection is idempotent.
    const secondResult = vm.runInContext(bundleJs, env.context);
    assert.equal(secondResult, "ALREADY_INJECTED");

    // 3. CSS injected via adoptedStyleSheets.
    const bridge = env.sandbox.window.__SPONSOR_SKIP_SAFARI__;
    assert.equal(bridge.getCssMethod(), "adopted");
    assert.equal(env.sandbox.document.adoptedStyleSheets.length, 1);
    assert.ok(env.sandbox.document.adoptedStyleSheets[0].cssText.includes(".sponsor-skip-button"));

    // 4. Wait for async caption loading and poll() detectSegmentsFromTranscript request.
    let detectRequest = null;
    await waitUntil(function () {
      const polled = bridge.poll();
      if (polled === "IDLE") {
        return false;
      }
      const parsed = JSON.parse(polled);
      for (const req of parsed.requests || []) {
        if (req.type === "detectSegmentsFromTranscript") {
          detectRequest = req;
          return true;
        }
      }
      return false;
    }, 2000);

    assert.ok(detectRequest, "Expected detectSegmentsFromTranscript request from poll()");
    assert.equal(detectRequest.videoId, VIDEO_ID);
    assert.equal(detectRequest.language, "en");
    assert.equal(detectRequest.snippets.length, 4);
    assert.equal(detectRequest.snippets[1].text, "This video is sponsored by NordVPN.");

    // 5. Deliver detected sponsor segment { start: 26, end: 77 } via base64 payload.
    const deliveryPayload = {
      deliveries: [
        {
          requestId: detectRequest.requestId,
          cacheKey: detectRequest.cacheKey,
          response: {
            ok: true,
            method: "ml-v9",
            segments: [{ start: 26, end: 77 }],
          },
        },
      ],
    };
    const b64 = Buffer.from(JSON.stringify(deliveryPayload), "utf8").toString("base64");
    assert.equal(bridge.deliver(b64), "DELIVERED:1");

    const ready = await waitUntil(function () {
      const status = bridge.getStatus();
      return status && status.status === "ready";
    }, 1000);
    assert.ok(ready, "Expected bridge.getStatus().status === 'ready'");

    const skipButton = env.sandbox.document.querySelector("#movie_player .sponsor-skip-button");
    assert.ok(skipButton, "Expected .sponsor-skip-button inside #movie_player");

    // Seek into sponsor at t=35 -> button shows "· 42 s" (77 - 35 = 42).
    env.video.currentTime = 35;
    env.video.dispatchEvent({ type: "timeupdate", target: env.video });
    assert.equal(skipButton.classList.contains("sponsor-skip-hidden"), false);

    const durationLabel = skipButton.querySelector(".sponsor-skip-duration");
    assert.ok(durationLabel, "Expected .sponsor-skip-duration span inside button");
    assert.equal(durationLabel.textContent, "· 42 s");

    // Clicking the button seeks video.currentTime to 77 and hides the button.
    skipButton.click();
    assert.equal(env.video.currentTime, 77);
    assert.equal(skipButton.classList.contains("sponsor-skip-hidden"), true);

    // 6. setEnabled(false) immediately hides the button even while inside a segment.
    env.video.currentTime = 40;
    env.video.dispatchEvent({ type: "timeupdate", target: env.video });
    assert.equal(skipButton.classList.contains("sponsor-skip-hidden"), false);

    assert.equal(bridge.setEnabled(false), false);
    assert.equal(skipButton.classList.contains("sponsor-skip-hidden"), true);
  } finally {
    env.cleanup();
  }
});

test("Safari bundle falls back to nonce-aware <style> tag when adoptedStyleSheets is unavailable", () => {
  const bundleJs = loadAssembledSafariBundle();
  const env = createSafariSandbox({
    useAdoptedStyleSheets: false,
    cspNonce: "yt-csp-nonce-abc",
  });

  try {
    const result = vm.runInContext(bundleJs, env.context);
    assert.equal(result, "INJECTED");

    const bridge = env.sandbox.window.__SPONSOR_SKIP_SAFARI__;
    assert.equal(bridge.getCssMethod(), "style");

    const styleEl = env.sandbox.document.getElementById("sponsor-skip-safari-style");
    assert.ok(styleEl, "Expected <style id='sponsor-skip-safari-style'> element in document");
    assert.equal(styleEl.getAttribute("nonce"), "yt-csp-nonce-abc");
    assert.ok(styleEl.textContent.includes(".sponsor-skip-button"));
    assert.equal(env.sandbox.window.chrome, undefined);
  } finally {
    env.cleanup();
  }
});

test("Safari bridge removes timed-out requests from pendingRequests and caps queue size", () => {
  const shimTemplate = fs.readFileSync(path.join(ROOT_DIR, "tools", "safari_bridge_shim.js"), "utf8");
  const harnessJs = shimTemplate
    .replace("/*__SAFARI_SHIM_CSS_JSON__*/", JSON.stringify(""))
    .replace("/*__SAFARI_SHIM_TRANSCRIPT_JS__*/", "")
    .replace("/*__SAFARI_SHIM_PAGE_BRIDGE_JS__*/", "")
    .replace("/*__SAFARI_SHIM_CONTENT_JS__*/", "window.__TEST_CHROME__ = chrome;");

  const env = createSafariSandbox({ useAdoptedStyleSheets: true });
  let nextTimerId = 1;
  const scheduledTimeouts = new Map();

  env.sandbox.setTimeout = function (fn, ms) {
    const id = nextTimerId++;
    scheduledTimeouts.set(id, { fn: fn, ms: ms });
    return id;
  };
  env.sandbox.clearTimeout = function (id) {
    scheduledTimeouts.delete(id);
  };
  env.sandbox.setInterval = function () {
    return 99999;
  };
  env.sandbox.clearInterval = function () {};

  function flushTimeoutsByDelay(targetMs) {
    const entries = Array.from(scheduledTimeouts.entries());
    for (const [id, entry] of entries) {
      if (entry.ms === targetMs && scheduledTimeouts.has(id)) {
        scheduledTimeouts.delete(id);
        entry.fn();
      }
    }
  }

  try {
    const res = vm.runInContext(harnessJs, env.context);
    assert.equal(res, "INJECTED");

    const bridge = env.sandbox.window.__SPONSOR_SKIP_SAFARI__;
    const chrome = env.sandbox.window.__TEST_CHROME__;
    assert.ok(chrome, "Expected test harness to capture lexical chrome shim");

    // 1. Timed-out request must be removed from pendingRequests so poll() stays IDLE.
    let timeoutResponse = null;
    chrome.runtime.sendMessage(
      {
        type: "detectSegmentsFromTranscript",
        videoId: "staleVid",
        language: "en",
        snippets: [{ text: "sponsored by Test", start: 10, duration: 4 }],
      },
      function (resp) {
        timeoutResponse = resp;
      }
    );

    flushTimeoutsByDelay(20000);
    assert.deepEqual({ ...timeoutResponse }, { ok: false, error: "Safari companion timeout" });
    assert.equal(bridge.poll(), "IDLE");

    // 2. Queue size is capped at 20; oldest requests are evicted cleanly without leaking timers.
    const responses = new Map();
    for (let i = 1; i <= 25; i += 1) {
      const vid = "vid_" + i;
      chrome.runtime.sendMessage(
        {
          type: "detectSegmentsFromTranscript",
          videoId: vid,
          language: "en",
          snippets: [{ text: "line " + i, start: 0, duration: 2 }],
        },
        function (resp) {
          responses.set(vid, resp);
        }
      );
    }

    // Flush immediate 0ms overflow callbacks.
    flushTimeoutsByDelay(0);
    for (let i = 1; i <= 5; i += 1) {
      assert.deepEqual(
        { ...responses.get("vid_" + i) },
        {
          ok: false,
          error: "Safari companion queue overflow",
        }
      );
    }
    assert.equal(responses.size, 5);
    assert.equal(scheduledTimeouts.size, 20);

    const polled = bridge.poll();
    assert.notEqual(polled, "IDLE");
    const parsed = JSON.parse(polled);
    assert.equal(parsed.requests.length, 20);
    assert.equal(parsed.requests[0].videoId, "vid_6");
    assert.equal(parsed.requests[19].videoId, "vid_25");
  } finally {
    env.cleanup();
  }
});
