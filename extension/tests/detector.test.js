const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const detector = require("../detector.js");

function makeSnippet(text, start, duration = 4) {
  return { text, start, duration };
}

test("keywordDetectSegments matches English and German sponsor reads with v5 padding", () => {
  const en = [
    makeSnippet("welcome back", 0),
    makeSnippet("this video is sponsored by Acme", 60),
    makeSnippet("use code SKIP for 20% off", 90),
    makeSnippet("back to the video", 120),
  ];
  assert.deepEqual(detector.keywordDetectSegments(en), [{ start: 55, end: 109 }]);

  const de = [
    makeSnippet("hallo zusammen", 0),
    makeSnippet("dieses video wird unterstützt von acme", 60),
    makeSnippet("mit dem code acme zehn prozent rabatt", 70),
  ];
  assert.deepEqual(detector.keywordDetectSegments(de), [{ start: 55, end: 89 }]);
});

test("tokenizeLikeSklearn matches Python (?u)\\b\\w\\w+\\b", () => {
  assert.deepEqual(detector.tokenizeLikeSklearn("Use code SKIP20! A b 12 über"), [
    "use",
    "code",
    "skip20",
    "12",
    "über",
  ]);
});

test("selectMethodForLanguage routes en to ml and others to keyword", () => {
  assert.equal(detector.selectMethodForLanguage("en"), "ml");
  assert.equal(detector.selectMethodForLanguage("de"), "keyword");
  assert.equal(detector.selectMethodForLanguage("fr"), "keyword");
});

test("ml-v5.json exists, is under 5 MB, and detects a sponsor block", () => {
  const modelPath = path.resolve(__dirname, "..", "models", "ml-v5.json");
  const stat = fs.statSync(modelPath);
  assert.ok(stat.size < 5 * 1024 * 1024, `Expected ml-v5.json < 5 MB, got ${stat.size}`);

  const model = JSON.parse(fs.readFileSync(modelPath, "utf8"));
  assert.equal(model.method, "ml-v5");
  assert.equal(model.end_offset_seconds, 4);

  const snippets = [
    makeSnippet("today we are building a desk from scratch", 0),
    makeSnippet("first let us measure the wood panels", 4),
    makeSnippet("before we start this video is sponsored by Squarespace", 60),
    makeSnippet("Squarespace is the all in one platform to build your website", 64),
    makeSnippet("use my link in the description for ten percent off your first purchase", 68),
    makeSnippet("head to squarespace.com and start your free trial today", 72),
    makeSnippet("thank you again to Squarespace for sponsoring this video", 76),
    makeSnippet("now let us cut the legs to size", 90),
  ];

  const segments = detector.mlDetectSegments(snippets, model);
  assert.ok(segments.length >= 1, "Expected at least one ML sponsor segment");
  assert.ok(segments[0].start >= 50 && segments[0].start <= 68);
  assert.ok(segments[0].end >= 68 && segments[0].end <= 90);
});
