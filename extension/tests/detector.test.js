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

test("ml-v7.json exists, is under 5 MB, and detects a sponsor block without right-edge overshoot", () => {
  const modelPath = path.resolve(__dirname, "..", "models", "ml-v7.json");
  const stat = fs.statSync(modelPath);
  assert.ok(stat.size < 5 * 1024 * 1024, `Expected ml-v7.json < 5 MB, got ${stat.size}`);

  const model = JSON.parse(fs.readFileSync(modelPath, "utf8"));
  assert.equal(model.method, "ml-v7");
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

test("Python-to-JS parity for keyword-v7 across EN, DE, negations, stops, and duration caps", () => {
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

// v7 parity on REAL captions: every live video (backend/data/eval/live, gitignored, so
// this runs only where the live set was collected) plus the reference videos and a few
// hand-made edge cases. Python and JavaScript must agree exactly on the anchor hits, the
// keyword segments and the anchor-adjusted segments.
test("Python-to-JS parity for v7 normalization, anchors and anchor boundaries", () => {
  const rootDir = path.resolve(__dirname, "..", "..");
  const pythonBin = path.join(rootDir, "backend", ".venv", "bin", "python");
  if (!fs.existsSync(pythonBin)) {
    return;
  }
  const cases = [
    [
      makeSnippet("Außerdem stecken da noch ganz viele andere&nbsp;&nbsp;", 50.64, 0),
      makeSnippet("today&amp;#39;s video sponsor, Journey Print.", 112.1, 3),
      makeSnippet("klickt dafür auf den Link in meiner", 179.8, 3.2),
      makeSnippet("Beschreibung und beeilt euch", 181.1, 4.1),
    ],
  ];
  // Only calibration and reference videos (never live_test) are used in dev parity tests.
  const liveFolder = fs.existsSync(path.join(rootDir, "backend", "data", "eval", "live_calib"))
    ? "eval/live_calib"
    : "eval/live";
  for (const folder of [liveFolder, "live_reference"]) {
    const dir = path.join(rootDir, "backend", "data", folder);
    if (!fs.existsSync(dir)) {
      continue;
    }
    for (const name of fs.readdirSync(dir).sort()) {
      if (name.endsWith(".json")) {
        cases.push(JSON.parse(fs.readFileSync(path.join(dir, name), "utf8")).snippets);
      }
    }
  }
  // Fixed fake classifier segments, so only the anchor rules are compared (the pruned
  // browser model differs slightly from the full Python model by design).
  const fakeSegments = [
    { start: 40, end: 115 },
    { start: 300, end: 330 },
  ];

  const pyOutput = execFileSync(
    pythonBin,
    [
      "-c",
      [
        "import json, sys",
        "sys.path.insert(0, 'backend')",
        "import keyword_detector, anchor_boundaries, caption_text",
        "data = json.loads(sys.stdin.read())",
        "out = []",
        "for snippets in data['cases']:",
        "    hits = keyword_detector.find_anchor_hits(snippets)",
        "    out.append({'texts': [caption_text.normalize_caption_text(s['text']) for s in snippets], 'hits': [list(h) for h in hits], 'keyword': keyword_detector.detect_segments(snippets), 'anchored': anchor_boundaries.adjust_segments_with_anchors(snippets, data['fake'], hits)})",
        "print(json.dumps(out))",
      ].join("\n"),
    ],
    { cwd: rootDir, input: JSON.stringify({ cases: cases, fake: fakeSegments }), encoding: "utf8", maxBuffer: 256 * 1024 * 1024 }
  );
  const pythonResults = JSON.parse(pyOutput);
  for (let i = 0; i < cases.length; i += 1) {
    const snippets = cases[i];
    const texts = snippets.map((snippet) => detector.normalizeCaptionText(snippet.text));
    const hits = detector.findAnchorHits(snippets);
    assert.deepEqual(texts, pythonResults[i].texts, `normalized text mismatch in case ${i}`);
    assert.deepEqual(hits, pythonResults[i].hits, `anchor hits mismatch in case ${i}`);
    assert.deepEqual(detector.keywordDetectSegments(snippets), pythonResults[i].keyword, `keyword mismatch in case ${i}`);
    assert.deepEqual(
      detector.adjustSegmentsWithAnchors(snippets, fakeSegments, hits),
      pythonResults[i].anchored,
      `anchor boundary mismatch in case ${i}`
    );
  }
});

test("Python and JS use the same v7 anchor pattern strings", () => {
  const pythonBin = path.resolve(__dirname, "..", "..", "backend", ".venv", "bin", "python");
  if (!fs.existsSync(pythonBin)) {
    return;
  }
  const pyOutput = execFileSync(
    pythonBin,
    ["-c", "import json, sys; sys.path.insert(0, 'backend'); import keyword_detector as k; print(json.dumps([k.INTRO_PATTERNS, k.CTA_PATTERNS, k.WEAK_PATTERNS]))"],
    { cwd: path.resolve(__dirname, "..", ".."), encoding: "utf8" }
  );
  assert.deepEqual(JSON.parse(pyOutput), [detector.INTRO_PATTERNS, detector.CTA_PATTERNS, detector.WEAK_PATTERNS]);
});
