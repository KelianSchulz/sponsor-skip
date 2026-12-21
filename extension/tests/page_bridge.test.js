const test = require("node:test");
const assert = require("node:assert/strict");

const {
  requestInputToUrl,
  parseTimedtextUrl,
  xhrResponseToText,
  snapshotCaptionStorage,
  restoreCaptionStorage,
  findTranscriptParams,
  pickAndroidCaptionTrack,
  parseChaptersFromDescription,
  extractChaptersFromWatchData,
  extractVideoMetadata,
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

test("pickAndroidCaptionTrack matches requested language and kind, falling back sensibly", function () {
  const tracks = [
    { languageCode: "en", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=en" },
    { languageCode: "de", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=de" },
    { languageCode: "de", kind: "asr", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=de&kind=asr" },
  ];

  const deManual = pickAndroidCaptionTrack(tracks, { languageCode: "de", kind: "" });
  assert.equal(deManual.languageCode, "de");
  assert.equal(deManual.kind, undefined);

  const deAsr = pickAndroidCaptionTrack(tracks, { languageCode: "de", kind: "asr" });
  assert.equal(deAsr.languageCode, "de");
  assert.equal(deAsr.kind, "asr");

  // Single English ASR track (like ou2hxM9-zIE):
  const asrOnly = [{ languageCode: "en", kind: "asr", baseUrl: "https://www.youtube.com/api/timedtext?v=2&lang=en&kind=asr" }];
  const pickedAsr = pickAndroidCaptionTrack(asrOnly, { languageCode: "en", kind: "asr" });
  assert.equal(pickedAsr.languageCode, "en");
  assert.equal(pickedAsr.kind, "asr");

  // Unknown requested language falls back to first non-translated track:
  const fallback = pickAndroidCaptionTrack(tracks, { languageCode: "fr", kind: "" });
  assert.equal(fallback.languageCode, "en");
  assert.equal(pickAndroidCaptionTrack([], { languageCode: "en", kind: "" }), null);
});

test("parseChaptersFromDescription parses valid YouTube chapter timestamps and rejects invalid lists", function () {
  const description = [
    "Check out our links below!",
    "0:00 Intro",
    "1:30 Sponsor - NordVPN",
    "2:45 Main Review",
    "1:05:10 Outro",
  ].join("\n");
  assert.deepEqual(parseChaptersFromDescription(description, 4200), [
    { title: "Intro", start: 0, end: 90 },
    { title: "Sponsor - NordVPN", start: 90, end: 165 },
    { title: "Main Review", start: 165, end: 3910 },
    { title: "Outro", start: 3910, end: 4200 },
  ]);

  // Fewer than 3 timestamps or not starting at 0:00 -> not chapters.
  assert.deepEqual(parseChaptersFromDescription("0:00 Intro\n1:00 End", 120), []);
  assert.deepEqual(parseChaptersFromDescription("0:10 Intro\n1:00 Mid\n2:00 End", 300), []);
});

test("extractChaptersFromWatchData extracts chapters only when videoId matches and prefers description chapters", function () {
  const watchData = {
    currentVideoEndpoint: { watchEndpoint: { videoId: "vid12345678" } },
    playerOverlays: {
      playerOverlayRenderer: {
        decoratedPlayerBarRenderer: {
          decoratedPlayerBarRenderer: {
            playerBar: {
              multiMarkersPlayerBarRenderer: {
                markersMap: [
                  {
                    key: "AUTO_CHAPTERS",
                    value: {
                      chapters: [
                        { chapterRenderer: { title: { simpleText: "Auto 1" }, timeRangeStartMillis: 0 } },
                        { chapterRenderer: { title: { simpleText: "Auto 2" }, timeRangeStartMillis: 100000 } },
                      ],
                    },
                  },
                  {
                    key: "DESCRIPTION_CHAPTERS",
                    value: {
                      chapters: [
                        { chapterRenderer: { title: { simpleText: "Intro" }, timeRangeStartMillis: 0 } },
                        { chapterRenderer: { title: { runs: [{ text: "Werbung" }] }, timeRangeStartMillis: 60000 } },
                        { chapterRenderer: { title: { simpleText: "Hauptteil" }, timeRangeStartMillis: 120000 } },
                      ],
                    },
                  },
                ],
              },
            },
          },
        },
      },
    },
  };

  assert.deepEqual(extractChaptersFromWatchData(watchData, "vid12345678", 300), [
    { title: "Intro", start: 0, end: 60 },
    { title: "Werbung", start: 60, end: 120 },
    { title: "Hauptteil", start: 120, end: 300 },
  ]);
  // Stale SPA response for another video must be rejected.
  assert.deepEqual(extractChaptersFromWatchData(watchData, "otherVideo1", 300), []);

  // extractVideoMetadata falls back to description timestamps when watchData does not match.
  const playerResponse = {
    videoDetails: {
      videoId: "otherVideo1",
      lengthSeconds: "200",
      shortDescription: "0:00 Start\n0:40 Sponsor\n1:30 Topic",
    },
  };
  assert.deepEqual(extractVideoMetadata(playerResponse, [watchData], "otherVideo1"), {
    videoDuration: 200,
    chapters: [
      { title: "Start", start: 0, end: 40 },
      { title: "Sponsor", start: 40, end: 90 },
      { title: "Topic", start: 90, end: 200 },
    ],
  });
});
