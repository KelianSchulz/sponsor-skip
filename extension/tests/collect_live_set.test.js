const test = require("node:test");
const assert = require("node:assert/strict");

const collector = require("../../tools/collect_live_set.js");

test("segmentsByCategoryFromApi separates all 5 SponsorBlock categories and applies filters", () => {
  const apiResponse = [
    { category: "sponsor", actionType: "skip", votes: 3, segment: [100, 160] },
    { category: "sponsor", actionType: "skip", votes: 1, segment: [200, 205] }, // < 10 s filtered
    { category: "sponsor", actionType: "skip", votes: -2, segment: [300, 360] }, // downvoted filtered
    { category: "selfpromo", actionType: "skip", votes: 0, segment: [400, 420] },
    { category: "interaction", actionType: "skip", votes: 1, segment: [450, 460] },
    { category: "intro", actionType: "skip", votes: 2, segment: [0, 12] },
    { category: "outro", actionType: "skip", votes: 1, segment: [900, 930] },
    { category: "outro", actionType: "mute", votes: 5, segment: [940, 960] }, // non-skip ignored
  ];

  const byCat = collector.segmentsByCategoryFromApi(apiResponse);
  assert.deepEqual(byCat.sponsor, [{ start: 100, end: 160 }]);
  assert.deepEqual(byCat.selfpromo, [{ start: 400, end: 420 }]);
  assert.deepEqual(byCat.interaction, [{ start: 450, end: 460 }]);
  assert.deepEqual(byCat.intro, [{ start: 0, end: 12 }]);
  assert.deepEqual(byCat.outro, [{ start: 900, end: 930 }]);
  assert.deepEqual(collector.sponsorSegmentsFromApi(apiResponse), [{ start: 100, end: 160 }]);
});

test("detectPayloadFormat and spokenLanguageOf identify browser formats and original ASR", () => {
  assert.equal(collector.detectPayloadFormat('{"events":[]}'), "json3");
  assert.equal(collector.detectPayloadFormat('<timedtext format="3"><body/></timedtext>'), "srv3");
  assert.equal(collector.detectPayloadFormat("<transcript><text>hi</text></transcript>"), "srv1");
  assert.equal(
    collector.spokenLanguageOf([
      { languageCode: "de", kind: "asr", vssId: "a.de" },
      { languageCode: "en", kind: "asr", vssId: "a.en" },
    ]),
    "de"
  );
});
