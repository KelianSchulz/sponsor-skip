const test = require("node:test");
const assert = require("node:assert/strict");

const {
  requestInputToUrl,
  parseTimedtextUrl,
  xhrResponseToText,
  snapshotCaptionStorage,
  restoreCaptionStorage,
  findTranscriptParams,
} = require("../page_bridge.js");

// Minimal stand-in for window.localStorage (same methods page_bridge.js uses).
function createFakeStorage(initialEntries) {
  const data = new Map(Object.entries(initialEntries));
  return {
    get length() {
      return data.size;
    },
    key: function (index) {
      const keys = Array.from(data.keys());
      return index < keys.length ? keys[index] : null;
    },
    getItem: function (key) {
      return data.has(key) ? data.get(key) : null;
    },
    setItem: function (key, value) {
      data.set(key, String(value));
    },
    removeItem: function (key) {
      data.delete(key);
    },
    toObject: function () {
      return Object.fromEntries(data);
    },
  };
}

test("requestInputToUrl handles string, URL and Request-like inputs", function () {
  assert.equal(requestInputToUrl("/api/timedtext?v=a"), "/api/timedtext?v=a");
  assert.equal(requestInputToUrl(new URL("https://www.youtube.com/api/timedtext?v=a")), "https://www.youtube.com/api/timedtext?v=a");
  assert.equal(requestInputToUrl({ url: "https://www.youtube.com/api/timedtext?v=b" }), "https://www.youtube.com/api/timedtext?v=b");
  assert.equal(requestInputToUrl(undefined), "");
});

test("parseTimedtextUrl reads videoId and language, preferring the translation language", function () {
  assert.deepEqual(
    parseTimedtextUrl("https://www.youtube.com/api/timedtext?v=ERxntvNp4Kc&lang=en&kind=asr&fmt=json3&pot=abc&exp=xpe&c=WEB"),
    { videoId: "ERxntvNp4Kc", language: "en", isAutoTranslated: false }
  );
  assert.deepEqual(
    parseTimedtextUrl("/api/timedtext?v=abc&lang=en-US&tlang=de"),
    { videoId: "abc", language: "de", isAutoTranslated: true }
  );
  assert.equal(parseTimedtextUrl("/api/timedtext?lang=en"), null);
  assert.equal(parseTimedtextUrl("https://www.youtube.com/watch?v=abc"), null);
  assert.equal(parseTimedtextUrl(null), null);
});

test("xhrResponseToText supports text, json and arraybuffer responses", function () {
  assert.equal(xhrResponseToText("", null, "<transcript/>"), "<transcript/>");
  assert.equal(xhrResponseToText("text", null, "abc"), "abc");
  assert.equal(xhrResponseToText("json", { events: [] }, null), '{"events":[]}');
  const bytes = new TextEncoder().encode('{"events":[]}');
  assert.equal(xhrResponseToText("arraybuffer", bytes.buffer, null), '{"events":[]}');
  assert.equal(xhrResponseToText("blob", {}, null), "");
});

test("restoreCaptionStorage puts caption preferences back exactly and ignores other keys", function () {
  const storage = createFakeStorage({
    "yt-player-caption-persistence": '{"data":"false"}',
    "yt-player-volume": "50",
  });
  const snapshot = snapshotCaptionStorage(storage);
  assert.deepEqual(snapshot, { "yt-player-caption-persistence": '{"data":"false"}' });

  // What YouTube did in the live diagnostic run when captions were switched on:
  storage.setItem("yt-player-caption-sticky-language", '{"data":"en"}');
  storage.setItem("yt-player-caption-persistence", '{"data":"true"}');
  storage.setItem("yt-player-volume", "80");

  restoreCaptionStorage(storage, snapshot);
  assert.deepEqual(storage.toObject(), {
    "yt-player-caption-persistence": '{"data":"false"}',
    // Not a caption key: changed by the "user", must stay as it is now.
    "yt-player-volume": "80",
  });
});

test("restoreCaptionStorage re-adds a caption key that was removed", function () {
  const storage = createFakeStorage({ "yt-player-caption-sticky-language": '{"data":"de"}' });
  const snapshot = snapshotCaptionStorage(storage);
  storage.removeItem("yt-player-caption-sticky-language");
  restoreCaptionStorage(storage, snapshot);
  assert.deepEqual(storage.toObject(), { "yt-player-caption-sticky-language": '{"data":"de"}' });
});

test("findTranscriptParams only returns params of the requested video", function () {
  const watchResponse = {
    currentVideoEndpoint: { watchEndpoint: { videoId: "abc" } },
    engagementPanels: [
      { engagementPanelSectionListRenderer: { content: { continuationItemRenderer: { continuationEndpoint: { getTranscriptEndpoint: { params: "PARAMS123" } } } } } },
    ],
  };
  assert.equal(findTranscriptParams(watchResponse, "abc"), "PARAMS123");
  // Stale ytInitialData from the previous video after SPA navigation:
  assert.equal(findTranscriptParams(watchResponse, "other"), null);
  assert.equal(findTranscriptParams({ currentVideoEndpoint: { watchEndpoint: { videoId: "abc" } } }, "abc"), null);
  assert.equal(findTranscriptParams(null, "abc"), null);
});
