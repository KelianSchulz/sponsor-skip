const test = require("node:test");
const assert = require("node:assert/strict");

const {
  shortLanguageCode,
  selectCaptionTrack,
  parseJson3Transcript,
  parseXmlTranscript,
  parseGetTranscriptResponse,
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

test("selectCaptionTrack prefers manual track matching ASR spoken language over translated manual English", function () {
  // Mirrors OouRau_BQGo (German video with manual .de, ASR a.de, and translated manual .en).
  const tracks = [
    { languageCode: "de", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=de" },
    { languageCode: "de", kind: "asr", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=de&kind=asr" },
    { languageCode: "en", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=en" },
  ];

  const selected = selectCaptionTrack(tracks);
  assert.equal(selected.languageCode, "de");
  assert.equal(selected.kind, undefined);
});

test("selectCaptionTrack takes the original ASR track, not the auto-dub ASR track", function () {
  // Mirrors 1RsKsEpUH3c / XPct6sCkkpU: German videos with YouTube auto-dubbing into English.
  const dubbed = [
    { languageCode: "de", kind: "asr", vssId: "a.de", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=de&kind=asr" },
    { languageCode: "en-US", kind: "asr", vssId: "a.en-US", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=en-US&kind=asr" },
  ];
  assert.equal(selectCaptionTrack(dubbed).vssId, "a.de");

  // A manual track in the preferred order still wins only if it matches the spoken language.
  const withManualGerman = [{ languageCode: "de", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=de" }].concat(dubbed);
  assert.equal(selectCaptionTrack(withManualGerman).kind, undefined);
  assert.equal(selectCaptionTrack(withManualGerman).languageCode, "de");
});

test("selectCaptionTrack keeps the single-ASR behaviour (no dubbing)", function () {
  const tracks = [
    { languageCode: "en", kind: "asr", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=en&kind=asr" },
    { languageCode: "de", kind: "asr", baseUrl: "https://www.youtube.com/api/timedtext?v=1&lang=de&kind=asr" },
  ];
  // Two ASR tracks, English first: English is the original here.
  assert.equal(selectCaptionTrack(tracks).languageCode, "en");
  assert.equal(selectCaptionTrack([tracks[1]]).languageCode, "de");
});

test("selectCaptionTrack returns null when no usable tracks exist", function () {
  assert.equal(selectCaptionTrack([]), null);
  assert.equal(selectCaptionTrack(null), null);
  assert.equal(selectCaptionTrack([{ languageCode: "en" }]), null);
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

test("parseGetTranscriptResponse and parseTranscriptPayload parse youtubei get_transcript JSON", function () {
  const sampleGetTranscript = {
    actions: [
      {
        updateEngagementPanelAction: {
          content: {
            transcriptRenderer: {
              content: {
                transcriptSearchPanelRenderer: {
                  body: {
                    transcriptSegmentListRenderer: {
                      initialSegments: [
                        {
                          transcriptSegmentRenderer: {
                            startMs: "12000",
                            endMs: "15500",
                            snippet: { runs: [{ text: "This video is " }, { text: "sponsored by Acme" }] },
                          },
                        },
                        {
                          transcriptSegmentRenderer: {
                            startMs: "16000",
                            endMs: "18000",
                            snippet: { simpleText: "   " },
                          },
                        },
                      ],
                    },
                  },
                },
              },
            },
          },
        },
      },
    ],
  };

  const expected = [{ text: "This video is sponsored by Acme", start: 12, duration: 3.5 }];
  assert.deepEqual(parseGetTranscriptResponse(sampleGetTranscript), expected);
  assert.deepEqual(parseTranscriptPayload(JSON.stringify(sampleGetTranscript)), expected);
});

test("parseTranscriptPayload handles ASR json3 as the player loads it (append events, line breaks)", function () {
  // Shape of a real kind=asr fmt=json3 response: a window event without segs,
  // word segments with tOffsetMs, and "aAppend" events that only carry "\n".
  const asrJson3 = JSON.stringify({
    wireMagic: "pb3",
    events: [
      { tStartMs: 0, dDurationMs: 90000, id: 1, wpWinPosId: 1, wsWinStyleId: 1 },
      { tStartMs: 1200, dDurationMs: 3000, wWinId: 1, segs: [{ utf8: "this" }, { utf8: " video", tOffsetMs: 240 }, { utf8: " is", tOffsetMs: 600 }] },
      { tStartMs: 2900, dDurationMs: 1300, wWinId: 1, aAppend: 1, segs: [{ utf8: "\n" }] },
      { tStartMs: 2910, dDurationMs: 2500, wWinId: 1, segs: [{ utf8: "sponsored" }, { utf8: " by", tOffsetMs: 400 }] },
    ],
  });

  assert.deepEqual(parseTranscriptPayload(asrJson3), [
    { text: "this video is", start: 1.2, duration: 3 },
    { text: "sponsored by", start: 2.91, duration: 2.5 },
  ]);
});

test("parseTranscriptPayload returns [] for broken or unknown JSON instead of throwing", function () {
  assert.deepEqual(parseTranscriptPayload("{not json"), []);
  assert.deepEqual(parseTranscriptPayload('{"responseContext": {}}'), []);
  assert.deepEqual(parseTranscriptPayload("   "), []);
  assert.deepEqual(parseTranscriptPayload(null), []);
});

test("parseGetTranscriptResponse skips section headers and tolerates a missing endMs", function () {
  const response = {
    actions: [
      {
        transcriptSegmentListRenderer: {
          initialSegments: [
            { transcriptSectionHeaderRenderer: { startMs: "0", endMs: "5000", snippet: { simpleText: "Intro" } } },
            { transcriptSegmentRenderer: { startMs: "500", snippet: { runs: [{ text: "Hallo &amp; willkommen" }] } } },
            { transcriptSegmentRenderer: { startMs: "abc", endMs: "900", snippet: { simpleText: "broken start" } } },
          ],
        },
      },
    ],
  };

  // get_transcript text is plain JSON, so "&amp;" stays literal (no HTML decoding here).
  assert.deepEqual(parseGetTranscriptResponse(response), [
    { text: "Hallo &amp; willkommen", start: 0.5, duration: 0 },
  ]);
});
