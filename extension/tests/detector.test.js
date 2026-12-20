const test = require("node:test");
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const detector = require("../detector.js");

function makeSnippet(text, start, duration = 4) {
  return { text, start, duration };
}

test("keywordDetectSegments matches English and German sponsor reads with v6 role-aware boundaries", () => {
  const en = [
    makeSnippet("welcome back", 0),
    makeSnippet("this video is sponsored by Acme", 60),
    makeSnippet("use code SKIP for 20% off", 90),
    makeSnippet("back to the video", 120),
  ];
  assert.deepEqual(detector.keywordDetectSegments(en), [{ start: 55, end: 93 }]);

  const de = [
    makeSnippet("hallo zusammen", 0),
    makeSnippet("dieses video wird unterstützt von acme", 60),
    makeSnippet("mit dem code acme zehn prozent rabatt", 70),
  ];
  assert.deepEqual(detector.keywordDetectSegments(de), [{ start: 55, end: 73 }]);

  // Standalone CTA extends backward without trailing overshoot:
  const ctaOnly = [
    makeSnippet("intro", 0),
    makeSnippet("erster Link in der Videobeschreibung.", 300),
  ];
  assert.deepEqual(detector.keywordDetectSegments(ctaOnly), [{ start: 275, end: 303 }]);

  // Negations and compound substrings ("Bewerbungsgespräch", "Discounter") are ignored:
  assert.equal(detector.snippetContainsKeyword("this video is not sponsored"), false);
  assert.equal(detector.snippetContainsKeyword("ein Bewerbungsgespräch bei Northvolt"), false);
  assert.equal(detector.snippetContainsKeyword("akademischen Discounter"), false);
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

test("selectMethodForLanguage routes en to ml and others appropriately", () => {
  assert.equal(detector.selectMethodForLanguage("en"), "ml");
  assert.equal(
    detector.selectMethodForLanguage("de"),
    detector.GERMAN_DETECTION_ENABLED ? "keyword" : "unsupported_de"
  );
  assert.equal(detector.selectMethodForLanguage("fr"), "keyword");
});

test("ml-v6.json exists, is under 5 MB, and detects a sponsor block without right-edge overshoot", () => {
  const modelPath = path.resolve(__dirname, "..", "models", "ml-v6.json");
  const stat = fs.statSync(modelPath);
  assert.ok(stat.size < 5 * 1024 * 1024, `Expected ml-v6.json < 5 MB, got ${stat.size}`);

  const model = JSON.parse(fs.readFileSync(modelPath, "utf8"));
  assert.equal(model.method, "ml-v6");
  assert.equal(model.end_offset_seconds, 2);
  assert.equal(model.max_snippet_duration, 4);
  assert.equal(model.right_trim_threshold, 0.3);

  const snippets = [
    makeSnippet("today we are building a desk from scratch", 0),
    makeSnippet("first let us measure the wood panels", 4),
    makeSnippet("before we start this video is sponsored by Squarespace", 60),
    makeSnippet("Squarespace is the all in one platform to build your website", 64),
    makeSnippet("use my link in the description for ten percent off your first purchase", 68),
    makeSnippet("head to squarespace.com and start your free trial today", 72),
    makeSnippet("thank you again to Squarespace for sponsoring this video", 76),
    makeSnippet("now let us cut the legs to size", 80),
    makeSnippet("measure twice and cut once along the penciled line", 84),
  ];

  const segments = detector.mlDetectSegments(snippets, model);
  assert.ok(segments.length >= 1, "Expected at least one ML sponsor segment");
  assert.ok(segments[0].start >= 50 && segments[0].start <= 68);
  assert.ok(segments[0].end >= 68 && segments[0].end <= 80);
});

test("Python-to-JS parity for keyword-v6 across EN, DE, negations, stops, and duration caps", () => {
  const pythonBin = path.resolve(__dirname, "..", "..", "backend", ".venv", "bin", "python");
  if (!fs.existsSync(pythonBin)) {
    return;
  }

  const cases = [
    [
      makeSnippet("welcome", 0),
      makeSnippet("this video is sponsored by Acme", 60, 4),
      makeSnippet("use code SKIP for 20% off", 95, 18),
      makeSnippet("that is a big discount on time", 110, 4),
    ],
    [
      makeSnippet("hallo", 0),
      makeSnippet("unser heutiger Sponsor", 66.68, 5.04),
      makeSnippet("CT3003 bekommt ihr auf incogni.com/ct3003 60 Prozent Rabatt aufs Jahresabo. Werbung Ende.", 118.12, 10.72),
      makeSnippet("ein Bewerbungsgespräch bei Northvolt", 280.6, 4),
    ],
    [
      makeSnippet("this video is not sponsored by anyone", 10, 4),
      makeSnippet("erster Link in der Videobeschreibung.", 333.6, 3.7),
    ],
    [
      makeSnippet("sponsored by Beta", 2, 4),
      makeSnippet("unrelated talk", 200, 4),
    ],
  ];

  const pyOutput = execFileSync(
    pythonBin,
    [
      "-c",
      [
        "import json, sys",
        "sys.path.insert(0, 'backend')",
        "import keyword_detector",
        "cases = json.loads(sys.stdin.read())",
        "print(json.dumps([keyword_detector.detect_segments(c) for c in cases]))",
      ].join("; "),
    ],
    {
      cwd: path.resolve(__dirname, "..", ".."),
      input: JSON.stringify(cases),
      encoding: "utf8",
    }
  );

  const pythonResults = JSON.parse(pyOutput);
  for (let i = 0; i < cases.length; i += 1) {
    const jsResult = detector.keywordDetectSegments(cases[i]);
    assert.deepEqual(jsResult, pythonResults[i], `Mismatch on parity case ${i}`);
  }
});
