// Timestamps per caption source: every source the extension can get captions from
// must give the same snippet times in SECONDS, so the button appears at the real
// playback position. The fixtures hold the same three cues (1RsKsEpUH3c, 1:48-1:55)
// in each source's format:
//   - innertube_android_srv3.xml: real excerpt of an innertube_android baseUrl answer (srv3, ms)
//   - player_json3.json: the player's own /api/timedtext answer (json3, ms), shape as seen live
//   - get_transcript.json: youtubei/v1/get_transcript answer (startMs/endMs as strings)
//   - timedtext_srv1.xml: classic XML (seconds) - the format youtube-transcript-api reads,
//     i.e. what the training data was built from.

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const path = require("path");

const { parseTranscriptPayload } = require("../transcript.js");
const { detectPayloadFormat } = require("../../tools/collect_live_set.js");

function readFixture(name) {
  return fs.readFileSync(path.join(__dirname, "fixtures", name), "utf8");
}

const EXPECTED = [
  { text: "and instead immortalize them in a", start: 108.246, duration: 2.74 },
  { text: "personal photo book, which brings me to", start: 110.039, duration: 3.056 },
  { text: "today's video sponsor, Journey Print.", start: 112.148, duration: 2.951 },
];

const SOURCES = [
  { name: "innertube_android (srv3)", file: "innertube_android_srv3.xml", format: "srv3" },
  { name: "player interception (json3)", file: "player_json3.json", format: "json3" },
  { name: "get_transcript", file: "get_transcript.json", format: "get_transcript" },
  { name: "timedtext srv1 (training data format)", file: "timedtext_srv1.xml", format: "srv1" },
];

for (const source of SOURCES) {
  test(source.name + ": seconds, no offset, no rounding, empty append lines dropped", function () {
    const payload = readFixture(source.file);
    assert.equal(detectPayloadFormat(payload), source.format);
    const snippets = parseTranscriptPayload(payload);
    assert.equal(snippets.length, EXPECTED.length);
    for (let index = 0; index < EXPECTED.length; index += 1) {
      assert.equal(snippets[index].text, EXPECTED[index].text);
      // Exact equality: ms -> s must be a plain division by 1000 (no rounding to 0.1 s).
      assert.equal(snippets[index].start, EXPECTED[index].start);
      assert.ok(Math.abs(snippets[index].duration - EXPECTED[index].duration) < 1e-9);
    }
  });
}

test("all sources agree on the start of the sponsor announcement", function () {
  const announcementStarts = [];
  for (const source of SOURCES) {
    const snippets = parseTranscriptPayload(readFixture(source.file));
    announcementStarts.push(snippets[2].start);
  }
  for (const start of announcementStarts) {
    assert.equal(start, announcementStarts[0]);
  }
});
