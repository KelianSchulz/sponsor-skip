// In-browser sponsor detection: ports keyword-v7 and ml-v7 (TF-IDF + LogReg + anchor
// boundaries) plus shared segment_merging logic from the Python backend.

const KEYWORD_DETECTOR_VERSION = 7;
const KEYWORD_METHOD_NAME = "keyword-v" + KEYWORD_DETECTOR_VERSION;
const ML_DEFAULT_METHOD_NAME = "ml-v7";

// Controls whether German keyword detection is active in the Store build.
// Kept active when German p90 overshoot <= 5 s; toggled off otherwise.
const GERMAN_DETECTION_ENABLED = true;

// Cap trailing snippet duration so silence/music gaps never push segment ends into real content.
const MAX_SNIPPET_DURATION_SECONDS = 4.0;

const NEGATION_PHRASES = [
  "not sponsored",
  "not sponsoring",
  "isn't sponsored",
  "no sponsor",
  "nicht gesponsert",
  "kein sponsor",
  "keine bezahlte werbung",
];

// Same pattern strings as keyword_detector.py (a parity test compares both lists).
// Matched on normalizeText() output: lower case, punctuation removed.
const INTRO_PATTERNS = [
  // English
  "\\bsponsored by\\b",
  "\\bsponsor of (this|today's|the) video\\b",
  "\\btoday's (video )?sponsor\\b",
  "\\bthanks to (our|today's|this video's) sponsor\\b",
  "\\bbrought to you by\\b",
  "\\bthank you to\\b",
  // German
  "sponsert",
  "\\bunser sponsor\\b",
  "\\bheutigen? sponsor\\b",
  "\\bheutiger sponsor\\b",
  "\\bsponsor (dieses|des|von diesem) videos?\\b",
  "\\bunterstützt von\\b",
  "\\bpräsentiert von\\b",
  "\\bwerbepartner\\b",
  "\\bin kooperation mit\\b",
];

const CTA_PATTERNS = [
  // English
  "\\bpromo code\\b",
  "\\buse (my |the |our )?code\\b",
  "\\buse my link\\b",
  "\\blink (is )?(in|down in|below in) (the|my|our) description\\b",
  "\\d ?% off\\b",
  "\\bpercent off\\b",
  "\\bfree trial\\b",
  "\\.com/",
  "\\bfor sponsoring\\b",
  // German
  "\\bsponsern\\b",
  "\\b(rabatt|gutschein)code\\b",
  "\\b(mit|nutzt|benutzt|verwendet) (dafür )?(dem|meinem|meinen|unserem|unseren|den) code\\b",
  "\\d ?(%|prozent) rabatt\\b",
  "\\blink (ist |findet ihr |findest du )?(unten |direkt )?in (der|meiner|unserer) (video)?beschreibung\\b",
  "\\bwerbung ende\\b",
  "\\bend of advertisement\\b",
];

const WEAK_PATTERNS = [
  "\\bsponsor(ed|ing|s)?\\b",
  "\\bdiscount\\b",
  "\\bsign up\\b",
  "\\bwerbung\\b",
];

const EXPLICIT_STOP_PHRASES = [
  "werbung ende",
  "end of advertisement",
];

// JavaScript's \b only knows ASCII letters; Python's knows all Unicode letters.
// This replacement gives \b Python's meaning, so "ü" counts as a letter in both.
const UNICODE_WORD_BOUNDARY =
  "(?:(?<![\\p{L}\\p{N}_])(?=[\\p{L}\\p{N}_])|(?<=[\\p{L}\\p{N}_])(?![\\p{L}\\p{N}_]))";

function compilePythonPattern(pattern) {
  // "g": find every match (needed to check where each one starts), "u": Unicode classes.
  return new RegExp(pattern.split("\\b").join(UNICODE_WORD_BOUNDARY), "gu");
}

const INTRO_REGEXES = INTRO_PATTERNS.map(compilePythonPattern);
const CTA_REGEXES = CTA_PATTERNS.map(compilePythonPattern);
const WEAK_REGEXES = WEAK_PATTERNS.map(compilePythonPattern);

const SPONSOR_KEYWORDS = INTRO_PATTERNS.concat(CTA_PATTERNS, WEAK_PATTERNS);

const KEYWORD_SHORT_GAP_SECONDS = 20;
const KEYWORD_LONG_GAP_TO_CTA_SECONDS = 85;
const KEYWORD_MAX_CTA_TO_WEAK_GAP_SECONDS = 5;
const KEYWORD_PADDING_BEFORE_SECONDS = 5;
const KEYWORD_CTA_ONLY_PADDING_BEFORE_SECONDS = 25;
const KEYWORD_INTRO_ONLY_PADDING_AFTER_SECONDS = 12;
const KEYWORD_WEAK_ONLY_PADDING_AFTER_SECONDS = 4;
const KEYWORD_CTA_END_OFFSET_SECONDS = 1;
const KEYWORD_MIN_SEGMENT_SECONDS = 8;
const KEYWORD_SPAN_NO_POST_PADDING_SECONDS = 12;

// Matches Python's TfidfVectorizer default token_pattern = r"(?u)\b\w\w+\b".
const TOKEN_PATTERN = /[\p{L}\p{N}_]{2,}/gu;

function cappedSnippetEnd(snippet, maxDurationSeconds) {
  let duration = snippet.duration;
  if (typeof maxDurationSeconds === "number" && duration > maxDurationSeconds) {
    duration = maxDurationSeconds;
  }
  return snippet.start + duration;
}

function groupSnippetsIntoClusters(snippets, maxGapSeconds, maxDurationSeconds) {
  const clusters = [];
  let currentCluster = [];

  for (const snippet of snippets) {
    if (currentCluster.length === 0) {
      currentCluster.push(snippet);
      continue;
    }

    const previousSnippet = currentCluster[currentCluster.length - 1];
    const previousSnippetEnd = cappedSnippetEnd(previousSnippet, maxDurationSeconds);
    const gap = snippet.start - previousSnippetEnd;

    if (gap <= maxGapSeconds) {
      currentCluster.push(snippet);
    } else {
      clusters.push(currentCluster);
      currentCluster = [snippet];
    }
  }

  if (currentCluster.length > 0) {
    clusters.push(currentCluster);
  }

  return clusters;
}

function groupIndicesIntoClusters(snippets, indices, maxGapSeconds, maxDurationSeconds) {
  const clusters = [];
  let currentCluster = [];

  for (const index of indices) {
    if (currentCluster.length === 0) {
      currentCluster.push(index);
      continue;
    }

    const previousSnippet = snippets[currentCluster[currentCluster.length - 1]];
    const previousSnippetEnd = cappedSnippetEnd(previousSnippet, maxDurationSeconds);
    const gap = snippets[index].start - previousSnippetEnd;

    if (gap <= maxGapSeconds) {
      currentCluster.push(index);
    } else {
      clusters.push(currentCluster);
      currentCluster = [index];
    }
  }

  if (currentCluster.length > 0) {
    clusters.push(currentCluster);
  }

  return clusters;
}

function clusterToSegment(cluster, maxDurationSeconds) {
  const firstSnippet = cluster[0];
  const lastSnippet = cluster[cluster.length - 1];
  return {
    start: firstSnippet.start,
    end: cappedSnippetEnd(lastSnippet, maxDurationSeconds),
  };
}

function segmentsFromProbabilities(
  snippets,
  probabilities,
  threshold,
  maxGapSeconds,
  minSegmentSeconds,
  endOffsetSeconds,
  options
) {
  const opts = options || {};
  const offset = endOffsetSeconds || 0;
  const maxSnippetDuration =
    typeof opts.maxSnippetDuration === "number" ? opts.maxSnippetDuration : MAX_SNIPPET_DURATION_SECONDS;
  const rightEdgeScoreFn = typeof opts.rightEdgeScoreFn === "function" ? opts.rightEdgeScoreFn : null;
  const rightTrimThreshold = typeof opts.rightTrimThreshold === "number" ? opts.rightTrimThreshold : 0;
  const rightTrimMaxSteps = typeof opts.rightTrimMaxSteps === "number" ? opts.rightTrimMaxSteps : 2;

  const sponsorIndices = [];
  for (let index = 0; index < snippets.length; index += 1) {
    if (probabilities[index] >= threshold) {
      sponsorIndices.push(index);
    }
  }

  const clusters = groupIndicesIntoClusters(snippets, sponsorIndices, maxGapSeconds, maxSnippetDuration);
  const segments = [];
  for (const cluster of clusters) {
    let endPosition = cluster.length - 1;
    if (rightEdgeScoreFn !== null && rightTrimThreshold > 0) {
      let steps = 0;
      while (endPosition > 0 && steps < rightTrimMaxSteps) {
        if (rightEdgeScoreFn(cluster[endPosition]) < rightTrimThreshold) {
          endPosition -= 1;
          steps += 1;
        } else {
          break;
        }
      }
    }

    const firstSnippet = snippets[cluster[0]];
    const lastSnippet = snippets[cluster[endPosition]];
    const start = firstSnippet.start;
    const rawEnd = cappedSnippetEnd(lastSnippet, maxSnippetDuration);
    const end = offset > 0 ? Math.max(start, rawEnd - offset) : rawEnd;
    if (end - start < minSegmentSeconds) {
      continue;
    }
    segments.push({ start: start, end: end });
  }
  return segments;
}

// Same as normalize_caption_text() in backend/caption_text.py: one clean-up for every
// caption source before keyword rules, context window and model (the training data
// had undecoded "&nbsp;", browser captions never do).
const CAPTION_NAMED_ENTITIES = [
  ["&nbsp;", " "],
  ["&amp;", "&"],
  ["&lt;", "<"],
  ["&gt;", ">"],
  ["&quot;", '"'],
  ["&apos;", "'"],
];

function decodeEntityNumber(numberText, base) {
  const code = Number.parseInt(numberText, base);
  if (!(code > 0 && code <= 0x10ffff)) {
    return "";
  }
  return String.fromCodePoint(code);
}

function normalizeCaptionText(text) {
  let normalized = String(text || "");
  // Twice: "&amp;#39;" becomes "&#39;" in the first round and "'" in the second.
  for (let round = 0; round < 2; round += 1) {
    for (const pair of CAPTION_NAMED_ENTITIES) {
      normalized = normalized.split(pair[0]).join(pair[1]);
    }
    normalized = normalized.replace(/&#(\d+);/g, function (match, digits) {
      return decodeEntityNumber(digits, 10);
    });
    normalized = normalized.replace(/&#x([0-9a-fA-F]+);/g, function (match, digits) {
      return decodeEntityNumber(digits, 16);
    });
  }
  normalized = normalized.split("\u00a0").join(" ");
  return normalized.replace(/\s+/g, " ").trim();
}

// Same steps as normalize_text() in keyword_detector.py.
function normalizeText(text) {
  let normalized = normalizeCaptionText(text).toLowerCase();
  normalized = normalized.split("\u2019").join("'").split("\u2018").join("'");
  normalized = normalized.replace(/[,!?;:"“”„«»()\[\]…–—_*-]/g, " ");
  normalized = normalized.replace(/\.(?=\s|$)/g, " ");
  normalized = normalized.replace(/\s*%\s*/g, " % ");
  normalized = normalized.replace(/\s+/g, " ");
  return normalized.trim();
}

function startsInFirstPart(regexes, joinedText, firstPartLength) {
  for (const regex of regexes) {
    regex.lastIndex = 0;
    let match = regex.exec(joinedText);
    while (match !== null) {
      if (match.index < firstPartLength) {
        return true;
      }
      // An empty match would not move lastIndex forward; step manually to avoid a loop.
      if (match[0].length === 0) {
        regex.lastIndex += 1;
      }
      match = regex.exec(joinedText);
    }
  }
  return false;
}

function classifyKeywordSnippet(text, nextText, previousText) {
  const own = normalizeText(text);
  const following = normalizeText(nextText);
  const previous = normalizeText(previousText);
  const negationWindow = (previous + " " + own + " " + following).trim();
  for (const phrase of NEGATION_PHRASES) {
    if (negationWindow.includes(phrase)) {
      return null;
    }
  }
  const joined = following ? own + " " + following : own;
  if (startsInFirstPart(CTA_REGEXES, joined, own.length)) {
    return "cta";
  }
  if (startsInFirstPart(INTRO_REGEXES, joined, own.length)) {
    return "intro";
  }
  for (const regex of WEAK_REGEXES) {
    regex.lastIndex = 0;
    if (regex.test(own)) {
      return "weak";
    }
  }
  return null;
}

function snippetContainsKeyword(text) {
  return classifyKeywordSnippet(text) !== null;
}

function findAnchorHits(snippets) {
  const hits = [];
  for (let index = 0; index < snippets.length; index += 1) {
    const previousText = index > 0 ? snippets[index - 1].text : "";
    const nextText = index + 1 < snippets.length ? snippets[index + 1].text : "";
    const role = classifyKeywordSnippet(snippets[index].text, nextText, previousText);
    if (role !== null) {
      hits.push([index, role]);
    }
  }
  return hits;
}

function hasExplicitStop(text) {
  const normalized = normalizeText(text);
  for (const phrase of EXPLICIT_STOP_PHRASES) {
    if (normalized.includes(phrase)) {
      return true;
    }
  }
  return false;
}

function clusterHasOpeningRole(cluster) {
  for (const item of cluster) {
    if (item.role === "intro" || item.role === "weak") {
      return true;
    }
  }
  return false;
}

function keywordDetectSegments(snippets) {
  if (!Array.isArray(snippets) || snippets.length === 0) {
    return [];
  }

  const labeledHits = [];
  for (const hit of findAnchorHits(snippets)) {
    labeledHits.push({ snippet: snippets[hit[0]], role: hit[1] });
  }
  if (labeledHits.length === 0) {
    return [];
  }

  const clusters = [];
  let currentCluster = [];
  let clusterClosedPair = false;

  for (const hit of labeledHits) {
    if (currentCluster.length === 0) {
      currentCluster = [hit];
      clusterClosedPair = false;
      continue;
    }

    const previous = currentCluster[currentCluster.length - 1];
    const previousEnd = cappedSnippetEnd(previous.snippet, MAX_SNIPPET_DURATION_SECONDS);
    const gap = hit.snippet.start - previousEnd;

    let canMerge = false;
    if (!hasExplicitStop(previous.snippet.text)) {
      if (gap <= KEYWORD_SHORT_GAP_SECONDS) {
        if (previous.role === "cta" && hit.role === "weak" && gap > KEYWORD_MAX_CTA_TO_WEAK_GAP_SECONDS) {
          canMerge = false;
        } else {
          canMerge = true;
        }
      } else if (gap <= KEYWORD_LONG_GAP_TO_CTA_SECONDS && hit.role === "cta" && !clusterClosedPair) {
        canMerge = true;
      }
    }

    if (canMerge) {
      if (clusterHasOpeningRole(currentCluster) && hit.role === "cta") {
        clusterClosedPair = true;
      }
      currentCluster.push(hit);
    } else {
      clusters.push(currentCluster);
      currentCluster = [hit];
      clusterClosedPair = false;
    }
  }

  if (currentCluster.length > 0) {
    clusters.push(currentCluster);
  }

  const segments = [];
  for (const cluster of clusters) {
    const first = cluster[0];
    const last = cluster[cluster.length - 1];
    const rawStart = first.snippet.start;
    const rawEnd = cappedSnippetEnd(last.snippet, MAX_SNIPPET_DURATION_SECONDS);
    const span = rawEnd - rawStart;

    let start;
    if (first.role === "cta" && cluster.length === 1) {
      start = Math.max(0, rawStart - KEYWORD_CTA_ONLY_PADDING_BEFORE_SECONDS);
    } else {
      start = Math.max(0, rawStart - KEYWORD_PADDING_BEFORE_SECONDS);
    }

    let end;
    if (last.role === "cta" || span >= KEYWORD_SPAN_NO_POST_PADDING_SECONDS) {
      end = Math.max(start, rawEnd - KEYWORD_CTA_END_OFFSET_SECONDS);
    } else if (last.role === "intro") {
      end = rawEnd + KEYWORD_INTRO_ONLY_PADDING_AFTER_SECONDS;
    } else {
      end = rawEnd + KEYWORD_WEAK_ONLY_PADDING_AFTER_SECONDS;
    }

    if (end - start < KEYWORD_MIN_SEGMENT_SECONDS) {
      continue;
    }
    segments.push({ start: start, end: end });
  }
  return segments;
}

function buildSnippetTexts(snippets, contextSnippets) {
  const texts = [];
  for (let index = 0; index < snippets.length; index += 1) {
    const firstIndex = Math.max(0, index - contextSnippets);
    const lastIndex = Math.min(snippets.length - 1, index + contextSnippets);
    const windowParts = [];
    for (let windowIndex = firstIndex; windowIndex <= lastIndex; windowIndex += 1) {
      windowParts.push(normalizeCaptionText(snippets[windowIndex].text));
    }
    texts.push(windowParts.join(" "));
  }
  return texts;
}

function buildCausalRightText(snippets, index, lookaheadSnippets) {
  const lastIndex = Math.min(snippets.length - 1, index + lookaheadSnippets);
  const windowParts = [];
  for (let windowIndex = index; windowIndex <= lastIndex; windowIndex += 1) {
    windowParts.push(normalizeCaptionText(snippets[windowIndex].text));
  }
  return windowParts.join(" ");
}

function tokenizeLikeSklearn(text) {
  if (!text) {
    return [];
  }
  const matches = String(text).toLowerCase().match(TOKEN_PATTERN);
  return matches === null ? [] : matches;
}

function scoreSnippetTextMl(text, model) {
  const tokens = tokenizeLikeSklearn(text);
  if (tokens.length === 0) {
    return 1 / (1 + Math.exp(-model.intercept));
  }

  // Count term frequencies for unigrams and bigrams present in model.features.
  const tf = new Map();
  for (let i = 0; i < tokens.length; i += 1) {
    const unigram = tokens[i];
    if (Object.prototype.hasOwnProperty.call(model.features, unigram)) {
      tf.set(unigram, (tf.get(unigram) || 0) + 1);
    }
    if (i + 1 < tokens.length) {
      const bigram = unigram + " " + tokens[i + 1];
      if (Object.prototype.hasOwnProperty.call(model.features, bigram)) {
        tf.set(bigram, (tf.get(bigram) || 0) + 1);
      }
    }
  }

  let normSquared = 0;
  let weightedSum = 0;
  for (const [term, count] of tf.entries()) {
    const entry = model.features[term];
    const idf = entry[0];
    const coef = entry[1];
    const tfidf = count * idf;
    normSquared += tfidf * tfidf;
    weightedSum += tfidf * coef;
  }

  const norm = normSquared > 0 ? Math.sqrt(normSquared) : 1;
  const logit = weightedSum / norm + model.intercept;
  return 1 / (1 + Math.exp(-logit));
}

// ---------- Anchor boundaries (same rules as backend/anchor_boundaries.py, ml-v7) ----------
// The classifier can start a segment during normal talk ABOUT ads and stop it right
// after the sponsor announcement (1RsKsEpUH3c). Boundaries are moved to the anchors.
const ANCHOR_MAX_LEAD_BEFORE_INTRO_SECONDS = 15;
const ANCHOR_INTRO_PADDING_BEFORE_SECONDS = 2;
const ANCHOR_MAX_TAIL_AFTER_INTRO_SECONDS = 20;
const ANCHOR_MAX_INTRO_TO_CTA_SECONDS = 150;
const ANCHOR_CTA_END_OFFSET_SECONDS = 1;
const ANCHOR_MIN_SEGMENT_SECONDS = 10;

function anchorTimes(snippets, anchorHits, wantedRole) {
  const times = [];
  for (const hit of anchorHits) {
    if (hit[1] === wantedRole) {
      const snippet = snippets[hit[0]];
      times.push([snippet.start, cappedSnippetEnd(snippet, MAX_SNIPPET_DURATION_SECONDS)]);
    }
  }
  times.sort(function (first, second) {
    return first[0] - second[0] || first[1] - second[1];
  });
  return times;
}

function firstCtaAfter(ctaTimes, afterSeconds, introStart) {
  for (const cta of ctaTimes) {
    if (cta[0] > afterSeconds && cta[0] - introStart <= ANCHOR_MAX_INTRO_TO_CTA_SECONDS) {
      return cta;
    }
  }
  return null;
}

function mergeSegments(segments) {
  const ordered = segments.slice().sort(function (first, second) {
    return first.start - second.start;
  });
  const merged = [];
  for (const segment of ordered) {
    if (merged.length > 0 && segment.start <= merged[merged.length - 1].end) {
      merged[merged.length - 1].end = Math.max(merged[merged.length - 1].end, segment.end);
    } else {
      merged.push({ start: segment.start, end: segment.end });
    }
  }
  return merged;
}

function adjustSegmentsWithAnchors(snippets, segments, anchorHits) {
  const introTimes = anchorTimes(snippets, anchorHits, "intro");
  const ctaTimes = anchorTimes(snippets, anchorHits, "cta");
  const adjusted = [];

  for (const segment of segments) {
    let start = segment.start;
    let end = segment.end;
    const introsInside = [];
    for (const intro of introTimes) {
      if (start <= intro[0] && intro[0] <= end) {
        introsInside.push(intro[0]);
      }
    }
    if (introsInside.length > 0) {
      const firstIntro = introsInside[0];
      if (firstIntro - start > ANCHOR_MAX_LEAD_BEFORE_INTRO_SECONDS) {
        start = Math.max(start, firstIntro - ANCHOR_INTRO_PADDING_BEFORE_SECONDS);
      }
      const lastIntro = introsInside[introsInside.length - 1];
      if (end - lastIntro <= ANCHOR_MAX_TAIL_AFTER_INTRO_SECONDS) {
        const cta = firstCtaAfter(ctaTimes, end, lastIntro);
        if (cta !== null) {
          end = Math.max(end, cta[1] - ANCHOR_CTA_END_OFFSET_SECONDS);
        }
      }
    }
    adjusted.push({ start: start, end: end });
  }

  for (const intro of introTimes) {
    const cta = firstCtaAfter(ctaTimes, intro[0], intro[0]);
    if (cta === null) {
      continue;
    }
    const pair = { start: Math.max(0, intro[0] - ANCHOR_INTRO_PADDING_BEFORE_SECONDS), end: cta[1] - ANCHOR_CTA_END_OFFSET_SECONDS };
    let touchesExisting = false;
    for (const segment of adjusted) {
      if (segment.start < pair.end && pair.start < segment.end) {
        touchesExisting = true;
        break;
      }
    }
    if (!touchesExisting) {
      adjusted.push(pair);
    }
  }

  const result = [];
  for (const segment of mergeSegments(adjusted)) {
    if (segment.end - segment.start >= ANCHOR_MIN_SEGMENT_SECONDS) {
      result.push(segment);
    }
  }
  return result;
}

function mlDetectSegments(snippets, model) {
  if (!Array.isArray(snippets) || snippets.length === 0 || !model || !model.features) {
    return [];
  }
  const texts = buildSnippetTexts(snippets, model.context_snippets);
  const probabilities = new Array(texts.length);
  for (let index = 0; index < texts.length; index += 1) {
    probabilities[index] = scoreSnippetTextMl(texts[index], model);
  }

  const maxSnippetDuration =
    typeof model.max_snippet_duration === "number" ? model.max_snippet_duration : MAX_SNIPPET_DURATION_SECONDS;
  const rightLookahead = typeof model.right_lookahead_snippets === "number" ? model.right_lookahead_snippets : 1;
  const effectiveLookahead = Math.min(rightLookahead, model.context_snippets);
  const rightTrimThreshold = typeof model.right_trim_threshold === "number" ? model.right_trim_threshold : 0;
  const rightTrimMaxSteps = typeof model.right_trim_max_steps === "number" ? model.right_trim_max_steps : 2;

  const segments = segmentsFromProbabilities(
    snippets,
    probabilities,
    model.threshold,
    model.max_gap_seconds,
    model.min_segment_seconds,
    model.end_offset_seconds,
    {
      maxSnippetDuration: maxSnippetDuration,
      rightTrimThreshold: rightTrimThreshold,
      rightTrimMaxSteps: rightTrimMaxSteps,
      rightEdgeScoreFn: function (snippetIndex) {
        const rightText = buildCausalRightText(snippets, snippetIndex, effectiveLookahead);
        return scoreSnippetTextMl(rightText, model);
      },
    }
  );
  // Older exported models (ml-v6.json) have no flag: they keep the v6 behaviour.
  if (model.use_anchor_boundaries !== true) {
    return segments;
  }
  return adjustSegmentsWithAnchors(snippets, segments, findAnchorHits(snippets));
}

function selectMethodForLanguage(language) {
  if (language === "en") {
    return "ml";
  }
  if (language === "de" && !GERMAN_DETECTION_ENABLED) {
    return "unsupported_de";
  }
  return "keyword";
}

function detectSegmentsLocal(snippets, language, mlModel) {
  const chosen = selectMethodForLanguage(language);
  if (chosen === "unsupported_de") {
    return {
      method: null,
      segments: [],
      unsupportedLanguage: "de",
    };
  }
  if (chosen === "ml" && mlModel && mlModel.features) {
    return {
      method: mlModel.method || ML_DEFAULT_METHOD_NAME,
      segments: mlDetectSegments(snippets, mlModel),
    };
  }
  return {
    method: KEYWORD_METHOD_NAME,
    segments: keywordDetectSegments(snippets),
  };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    KEYWORD_METHOD_NAME,
    ML_DEFAULT_METHOD_NAME,
    GERMAN_DETECTION_ENABLED,
    MAX_SNIPPET_DURATION_SECONDS,
    SPONSOR_KEYWORDS,
    cappedSnippetEnd,
    groupSnippetsIntoClusters,
    groupIndicesIntoClusters,
    clusterToSegment,
    segmentsFromProbabilities,
    classifyKeywordSnippet,
    snippetContainsKeyword,
    normalizeCaptionText,
    normalizeText,
    findAnchorHits,
    adjustSegmentsWithAnchors,
    INTRO_PATTERNS,
    CTA_PATTERNS,
    WEAK_PATTERNS,
    keywordDetectSegments,
    buildSnippetTexts,
    buildCausalRightText,
    tokenizeLikeSklearn,
    scoreSnippetTextMl,
    mlDetectSegments,
    selectMethodForLanguage,
    detectSegmentsLocal,
  };
}
