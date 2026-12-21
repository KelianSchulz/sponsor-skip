const test = require("node:test");
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const detector = require("../detector.js");

function makeSnippet(text, start, duration = 4) {
  return { text, start, duration };
}

test("keywordDetectSegments matches English and German sponsor reads with v8 role-aware boundaries and chapters", () => {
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

  // Direct sponsor chapter overrides overlapping detection:
  const withChapter = detector.keywordDetectSegments(en, {
    chapters: [
      { title: "Intro", start: 0, end: 58 },
      { title: "Sponsor", start: 58, end: 96 },
      { title: "Main", start: 96, end: 200 },
    ],
  });
  assert.deepEqual(withChapter, [{ start: 58, end: 95 }]);

  // Negations and compound substrings are ignored:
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

test("selectMethodForLanguage routes en to ml, de to ml_de, and others to keyword", () => {
  assert.equal(detector.selectMethodForLanguage("en"), "ml");
  assert.equal(
    detector.selectMethodForLanguage("de"),
    detector.GERMAN_DETECTION_ENABLED ? "ml_de" : "unsupported_de"
  );
  assert.equal(detector.selectMethodForLanguage("fr"), "keyword");
});

test("v9/v8 browser models (ml-v9.json + ml-de-v8.json) exist, are together under 10 MB, and detect EN/DE ads", () => {
  const enModelPath = path.resolve(__dirname, "..", "models", "ml-v9.json");
  const deModelPath = path.resolve(__dirname, "..", "models", "ml-de-v8.json");
  const enStat = fs.statSync(enModelPath);
  const deStat = fs.statSync(deModelPath);
  const totalBytes = enStat.size + deStat.size;
  assert.ok(totalBytes < 10 * 1024 * 1024, `Expected combined JSON models < 10 MB, got ${(totalBytes / (1024 * 1024)).toFixed(2)} MB`);

  const enModel = JSON.parse(fs.readFileSync(enModelPath, "utf8"));
  const deModel = JSON.parse(fs.readFileSync(deModelPath, "utf8"));
  assert.equal(enModel.method, "ml-v9");
  assert.equal(deModel.method, "ml-de-v8");
  assert.equal(enModel.use_extra_features, true);
  assert.equal(enModel.prox_after_intro_mode, "gated");
  assert.equal(enModel.decoder, "hmm");
  assert.equal(enModel.cta_cap_seconds, 11.0);
  assert.equal(enModel.early_pause_cut_seconds, 4.5);
  assert.equal(deModel.decoder, "hmm");

  const enSnippets = [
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
  const enSegs = detector.mlDetectSegments(enSnippets, enModel);
  assert.ok(enSegs.length >= 1, "Expected at least one EN ML sponsor segment");
  assert.ok(enSegs[0].start >= 50 && enSegs[0].start <= 68);
  assert.ok(enSegs[0].end >= 68 && enSegs[0].end <= 84);

  const deSnippets = [
    makeSnippet("hallo zusammen heute schauen wir uns das neue gehäuse an", 0),
    makeSnippet("bevor es losgeht wird dieses video unterstützt von nordvpn", 60),
    makeSnippet("mit nordvpn seid ihr sicher im internet unterwegs und schützt eure daten", 64),
    makeSnippet("nutzt meinen link in der videobeschreibung und meinen rabattcode", 68),
    makeSnippet("damit bekommt ihr vier monate gratis auf das zweijahresabo", 72),
    makeSnippet("vielen dank an unseren heutigen sponsor nordvpn", 76),
    makeSnippet("kommen wir jetzt zurück zu den messwerten der grafikkarte", 82),
    makeSnippet("im temperaturtest sehen wir hier deutliche unterschiede", 86),
  ];
  const deSegs = detector.mlDetectSegments(deSnippets, deModel);
  assert.ok(deSegs.length >= 1, "Expected at least one DE ML sponsor segment");
  assert.ok(deSegs[0].start >= 52 && deSegs[0].start <= 70);
  assert.ok(deSegs[0].end >= 70 && deSegs[0].end <= 84);
});

test("Python-to-JS exact parity for v8 normalization, anchors, extra features, HMM Viterbi, chapters, and end-to-end store detection", () => {
  const rootDir = path.resolve(__dirname, "..", "..");
  const pythonBin = path.join(rootDir, "backend", ".venv", "bin", "python");
  if (!fs.existsSync(pythonBin)) {
    return;
  }

  const enModel = JSON.parse(fs.readFileSync(path.resolve(__dirname, "..", "models", "ml-v9.json"), "utf8"));
  const deModel = JSON.parse(fs.readFileSync(path.resolve(__dirname, "..", "models", "ml-de-v8.json"), "utf8"));

  const cases = [
    {
      language: "de",
      video_duration: 300,
      chapters: [
        { title: "Intro", start: 0, end: 108 },
        { title: "Werbung", start: 108, end: 185 },
        { title: "Hauptteil", start: 185, end: 300 },
      ],
      snippets: [
        makeSnippet("Außerdem stecken da noch ganz viele andere&nbsp;&nbsp;", 50.64, 0),
        makeSnippet("today&amp;#39;s video sponsor, Journey Print.", 112.1, 3),
        makeSnippet("klickt dafür auf den Link in meiner", 179.8, 3.2),
        makeSnippet("Beschreibung und beeilt euch", 181.1, 4.1),
      ],
    },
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
        const record = JSON.parse(fs.readFileSync(path.join(dir, name), "utf8"));
        cases.push({
          video_id: record.video_id,
          language: record.language || "en",
          video_duration: record.video_duration || null,
          chapters: record.chapters || [],
          snippets: record.snippets || [],
        });
      }
    }
  }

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
        "import keyword_detector, anchor_boundaries, caption_text, chapter_detector, extra_features, store_detector",
        "data = json.loads(sys.stdin.read())",
        "out = []",
        "for item in data['cases']:",
        "    snippets = item['snippets']",
        "    chapters = item.get('chapters') or []",
        "    duration = item.get('video_duration')",
        "    lang = item.get('language') or 'en'",
        "    hits = keyword_detector.find_anchor_hits(snippets)",
        "    transitions = keyword_detector.find_transition_indices(snippets)",
        "    ex = extra_features.compute_extra_features(snippets, hits, chapters=chapters, video_duration=duration)",
        "    ex_gated = extra_features.compute_extra_features(snippets, hits, chapters=chapters, video_duration=duration, prox_mode='gated', transition_indices=transitions)",
        "    ex_off = extra_features.compute_extra_features(snippets, hits, chapters=chapters, video_duration=duration, prox_mode='off')",
        "    out.append({",
        "        'texts': [caption_text.normalize_caption_text(s['text']) for s in snippets],",
        "        'hits': [list(h) for h in hits],",
        "        'transitions': transitions,",
        "        'extra': ex,",
        "        'extra_gated': ex_gated,",
        "        'extra_off': ex_off,",
        "        'chapters': chapter_detector.sponsor_segments_from_chapters(chapters, snippets=snippets),",
        "        'keyword': keyword_detector.detect_segments(snippets, chapters=chapters, video_duration=duration),",
        "        'anchored': anchor_boundaries.adjust_segments_with_anchors(snippets, data['fake'], hits),",
        "        'capped': anchor_boundaries.cap_segments_after_cta(snippets, data['fake'], hits, 4.0, max_after_cta_early_seconds=2.0, transition_indices=transitions, transition_cut='early', early_pause_cut_seconds=4.5),",
        "        'store': store_detector.detect_segments(snippets, lang, chapters=chapters, video_duration=duration),",
        "    })",
        "print(json.dumps(out))",
      ].join("\n"),
    ],
    {
      cwd: rootDir,
      input: JSON.stringify({ cases: cases, fake: fakeSegments }),
      encoding: "utf8",
      maxBuffer: 256 * 1024 * 1024,
    }
  );

  const pythonResults = JSON.parse(pyOutput);
  for (let i = 0; i < cases.length; i += 1) {
    const item = cases[i];
    const snippets = item.snippets;
    const chapters = item.chapters;
    const duration = item.video_duration;
    const lang = item.language;

    const texts = snippets.map((snippet) => detector.normalizeCaptionText(snippet.text));
    const hits = detector.findAnchorHits(snippets);
    const transitions = detector.findTransitionIndices(snippets);
    assert.deepEqual(texts, pythonResults[i].texts, `normalized text mismatch in case ${i}`);
    assert.deepEqual(hits, pythonResults[i].hits, `anchor hits mismatch in case ${i}`);
    assert.deepEqual(transitions, pythonResults[i].transitions, `transition indices mismatch in case ${i}`);

    const jsExtra = detector.computeExtraFeatures(snippets, hits, chapters, duration, false);
    const jsExtraGated = detector.computeExtraFeatures(snippets, hits, chapters, duration, false, "gated", transitions);
    const jsExtraOff = detector.computeExtraFeatures(snippets, hits, chapters, duration, false, "off", transitions);
    for (const [label, jsRows, pyRows] of [
      ["extra", jsExtra, pythonResults[i].extra],
      ["extra_gated", jsExtraGated, pythonResults[i].extra_gated],
      ["extra_off", jsExtraOff, pythonResults[i].extra_off],
    ]) {
      assert.equal(jsRows.length, pyRows.length, `${label} length mismatch in case ${i}`);
      for (let r = 0; r < jsRows.length; r += 1) {
        for (let c = 0; c < jsRows[r].length; c += 1) {
          assert.ok(
            Math.abs(jsRows[r][c] - pyRows[r][c]) < 1e-9,
            `${label} mismatch in case ${i} row ${r} col ${c}: JS=${jsRows[r][c]} PY=${pyRows[r][c]}`
          );
        }
      }
    }

    assert.deepEqual(
      detector.sponsorSegmentsFromChapters(chapters, snippets),
      pythonResults[i].chapters,
      `chapter segments mismatch in case ${i}`
    );
    assert.deepEqual(
      detector.keywordDetectSegments(snippets, { chapters: chapters, videoDuration: duration }),
      pythonResults[i].keyword,
      `keyword mismatch in case ${i}`
    );
    assert.deepEqual(
      detector.adjustSegmentsWithAnchors(snippets, fakeSegments, hits),
      pythonResults[i].anchored,
      `anchor boundary mismatch in case ${i}`
    );
    assert.deepEqual(
      detector.capSegmentsAfterCta(snippets, fakeSegments, hits, 4.0, 2.0, transitions, "early", 4.5),
      pythonResults[i].capped,
      `cta cap mismatch in case ${i}`
    );

    // Full end-to-end Store parity (EN ml-v8 + DE ml-de-v8 HMM + chapters)!
    const jsStore = detector.detectSegmentsLocal(
      snippets,
      lang,
      { en: enModel, de: deModel },
      { chapters: chapters, videoDuration: duration }
    );
    assert.deepEqual(
      jsStore.segments,
      pythonResults[i].store,
      `End-to-end store parity mismatch on case ${i} (${item.video_id || "synthetic"}, lang=${lang})`
    );
  }
});

test("Python and JS use the exact same v8 anchor and chapter pattern strings", () => {
  const pythonBin = path.resolve(__dirname, "..", "..", "backend", ".venv", "bin", "python");
  if (!fs.existsSync(pythonBin)) {
    return;
  }
  const pyOutput = execFileSync(
    pythonBin,
    [
      "-c",
      "import json, sys; sys.path.insert(0, 'backend'); import keyword_detector as k, chapter_detector as c, extra_features as e; print(json.dumps([k.INTRO_PATTERNS, k.CTA_PATTERNS, k.WEAK_PATTERNS, k.TRANSITION_PATTERNS, c.SPONSOR_CHAPTER_PATTERNS, e.EXTRA_FEATURE_NAMES]))",
    ],
    { cwd: path.resolve(__dirname, "..", ".."), encoding: "utf8" }
  );
  assert.deepEqual(JSON.parse(pyOutput), [
    detector.INTRO_PATTERNS,
    detector.CTA_PATTERNS,
    detector.WEAK_PATTERNS,
    detector.TRANSITION_PATTERNS,
    detector.SPONSOR_CHAPTER_PATTERNS,
    detector.EXTRA_FEATURE_NAMES,
  ]);
});
