const test = require("node:test");
const assert = require("node:assert/strict");

const {
  shortLanguageCode,
  selectCaptionTrack,
  buildCaptionUrl,
  parseJson3Transcript,
  parseXmlTranscript,
  parseTranscriptPayload,
} = require("../transcript.js");

test("shortLanguageCode normalizes regional codes", function () {
  assert.equal(shortLanguageCode("en-US"), "en");
  assert.equal(shortLanguageCode("de-DE"), "de");
  assert.equal(shortLanguageCode("FR"), "fr");
  assert.equal(shortLanguageCode(""), "");
  assert.equal(shortLanguageCode(null), "");
});

test("selectCaptionTrack prefers manual English over ASR and German", function () {
  const tracks = [
    { languageCode: "en", kind: "asr", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=en&kind=asr" },
    { languageCode: "de", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=de" },
    { languageCode: "en-US", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=en-US" },
  ];

  const selected = selectCaptionTrack(tracks);
  assert.equal(selected.languageCode, "en-US");
});

test("selectCaptionTrack prefers manual German over ASR English", function () {
  const tracks = [
    { languageCode: "en", kind: "asr", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=en&kind=asr" },
    { languageCode: "de", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=de" },
  ];

  const selected = selectCaptionTrack(tracks);
  assert.equal(selected.languageCode, "de");
});

test("selectCaptionTrack prefers ASR preferred language over manual other language", function () {
  const tracks = [
    { languageCode: "fr", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=fr" },
    { languageCode: "de", kind: "asr", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=de&kind=asr" },
  ];

  const selected = selectCaptionTrack(tracks);
  assert.equal(selected.languageCode, "de");
});

test("selectCaptionTrack skips auto-translated tracks when non-translated exists", function () {
  const tracks = [
    { languageCode: "en", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=de&tlang=en" },
    { languageCode: "de", kind: "asr", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=de&kind=asr" },
  ];

  const selected = selectCaptionTrack(tracks);
  assert.equal(selected.languageCode, "de");
});

test("selectCaptionTrack returns null when no usable tracks exist", function () {
  assert.equal(selectCaptionTrack([]), null);
  assert.equal(selectCaptionTrack(null), null);
  assert.equal(selectCaptionTrack([{ languageCode: "en" }]), null);
});

test("buildCaptionUrl appends fmt=json3 without losing existing parameters", function () {
  const baseUrl = "https://www.youtube.com/api/timedtext?v=abc123&lang=en&pot=xyz";
  const result = buildCaptionUrl(baseUrl, "json3");
  const parsed = new URL(result);
  assert.equal(parsed.searchParams.get("v"), "abc123");
  assert.equal(parsed.searchParams.get("pot"), "xyz");
  assert.equal(parsed.searchParams.get("fmt"), "json3");

  const alreadyFormatted = "https://www.youtube.com/api/timedtext?v=abc123&fmt=srv3";
  assert.equal(buildCaptionUrl(alreadyFormatted, "json3"), alreadyFormatted);
});

test("parseJson3Transcript converts events to snippets in seconds", function () {
  const sampleJson3 = JSON.stringify({
    events: [
      { tStartMs: 0, dDurationMs: 2000, segs: [{ utf8: "\n" }] },
      {
        tStartMs: 60500,
        dDurationMs: 4200,
        segs: [{ utf8: "This video is " }, { utf8: "sponsored\nby Acme" }],
      },
      {
        tStartMs: 65000,
        segs: [{ utf8: "Use code SKIP" }],
      },
    ],
  });

  const snippets = parseJson3Transcript(sampleJson3);
  assert.deepEqual(snippets, [
    { text: "This video is sponsored by Acme", start: 60.5, duration: 4.2 },
    { text: "Use code SKIP", start: 65, duration: 0 },
  ]);
});

test("parseXmlTranscript parses classic timedtext XML and decodes entities", function () {
  const sampleXml = [
    '<?xml version="1.0" encoding="utf-8" ?>',
    "<transcript>",
    '<text start="12.5" dur="3.25">Sponsor &amp; Partner: Acme&#39;s &quot;Deal&quot;</text>',
    '<text start="16.0" dur="2.0">   </text>',
    "</transcript>",
  ].join("");

  const snippets = parseXmlTranscript(sampleXml);
  assert.deepEqual(snippets, [
    { text: 'Sponsor & Partner: Acme\'s "Deal"', start: 12.5, duration: 3.25 },
  ]);
});

test("parseXmlTranscript parses format=3 timedtext XML", function () {
  const sampleXml3 = [
    '<timedtext format="3"><body>',
    '<p t="1500" d="2500"><s>Hello</s> <s>world</s></p>',
    "</body></timedtext>",
  ].join("");

  const snippets = parseXmlTranscript(sampleXml3);
  assert.deepEqual(snippets, [
    { text: "Hello world", start: 1.5, duration: 2.5 },
  ]);
});

test("parseTranscriptPayload auto-detects JSON3 and XML and handles empty input", function () {
  assert.deepEqual(parseTranscriptPayload(""), []);
  assert.deepEqual(parseTranscriptPayload("   "), []);

  const jsonSnippets = parseTranscriptPayload('{"events":[{"tStartMs":1000,"dDurationMs":500,"segs":[{"utf8":"Hi"}]}]}');
  assert.deepEqual(jsonSnippets, [{ text: "Hi", start: 1, duration: 0.5 }]);

  const xmlSnippets = parseTranscriptPayload('<transcript><text start="2" dur="1">Hi</text></transcript>');
  assert.deepEqual(xmlSnippets, [{ text: "Hi", start: 2, duration: 1 }]);
});
