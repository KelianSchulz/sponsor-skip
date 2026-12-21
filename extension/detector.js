// In-browser sponsor detection: ports keyword-v8, ml-v8 (EN TF-IDF + extra features +
// anchors + chapters), and ml-de-v8 (DE TF-IDF + 2-state HMM Viterbi + chapters)
// from the Python backend with exact parity.

const KEYWORD_DETECTOR_VERSION = 8;
const KEYWORD_METHOD_NAME = "keyword-v" + KEYWORD_DETECTOR_VERSION;
const ML_DEFAULT_METHOD_NAME = "ml-v9";
const ML_DE_DEFAULT_METHOD_NAME = "ml-de-v8";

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

// Same pattern strings as TRANSITION_PATTERNS in backend/keyword_detector.py (parity-tested).
const TRANSITION_PATTERNS = [
  "\\b(back to|on with|onto) (the |this |today's |our |my )?(video|show|episode|story|topic|list|countdown|build|review|main event|content)\\b",
  "\\b(let's|lets|let us) (get |jump |dive |head |go )?(right )?(back|into it|into the video|started|begin)\\b",
  "\\bwith (all )?that (out of the way|being said|said)\\b",
  "^(and )?anyways?\\b",
  "\\banyways? (back|let's|lets|now|moving|on|today|here|we)\\b",
  "^(so|alright|all right|okay|ok|now) (let's|lets|back to|moving on|on with|today we|in today's|in this video|without further ado|with that|anyways?|first|here's|here is)\\b",
  "^(hi|hey|hello) (everyone|everybody|guys|folks|there|friends)\\b",
  "\\bwelcome (back )?to (the|my|another|this|today's)\\b",
  "\\bwithout further ado\\b",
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
  const unicodePattern = pattern.split("\\b").join(UNICODE_WORD_BOUNDARY).split("\\w").join("\\p{L}\\p{N}_");
  return new RegExp(unicodePattern, "gu");
}

const INTRO_REGEXES = INTRO_PATTERNS.map(compilePythonPattern);
const CTA_REGEXES = CTA_PATTERNS.map(compilePythonPattern);
const WEAK_REGEXES = WEAK_PATTERNS.map(compilePythonPattern);
const TRANSITION_REGEXES = TRANSITION_PATTERNS.map(compilePythonPattern);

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

function findTransitionIndices(snippets) {
  const indices = [];
  for (let index = 0; index < snippets.length; index += 1) {
    const own = normalizeText(snippets[index].text);
    if (!own) {
      continue;
    }
    const following = index + 1 < snippets.length ? normalizeText(snippets[index + 1].text) : "";
    const joined = following ? own + " " + following : own;
    if (startsInFirstPart(TRANSITION_REGEXES, joined, own.length)) {
      indices.push(index);
    }
  }
  return indices;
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

function keywordDetectSegments(snippets, options) {
  const opts = options || {};
  const chapterSegments = sponsorSegmentsFromChapters(opts.chapters, snippets);
  if (!Array.isArray(snippets) || snippets.length === 0) {
    return chapterSegments;
  }

  const labeledHits = [];
  for (const hit of findAnchorHits(snippets)) {
    labeledHits.push({ snippet: snippets[hit[0]], role: hit[1] });
  }
  if (labeledHits.length === 0) {
    return chapterSegments;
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
  return mergeChapterAndDetectedSegments(chapterSegments, segments);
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

function scoreSnippetLogitTfidf(text, model) {
  const tokens = tokenizeLikeSklearn(text);
  if (tokens.length === 0) {
    return model.intercept;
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
  return weightedSum / norm + model.intercept;
}

function scoreSnippetTextMl(text, model, extraRow) {
  let logit = scoreSnippetLogitTfidf(text, model);
  if (extraRow && model.extra_weights) {
    for (let i = 0; i < EXTRA_FEATURE_NAMES.length; i += 1) {
      const weight = model.extra_weights[EXTRA_FEATURE_NAMES[i]];
      if (typeof weight === "number") {
        logit += extraRow[i] * weight;
      }
    }
  }
  return 1 / (1 + Math.exp(-logit));
}

// ---------- Direct YouTube chapter boundaries (same as backend/chapter_detector.py) ----------
const MAX_CHAPTER_TITLE_LENGTH = 60;
const MIN_CHAPTER_SECONDS = 10.0;
const MAX_CHAPTER_SECONDS = 180.0;
const DEFAULT_CHAPTER_END_OFFSET_SECONDS = 1.0;
const DEFAULT_SILENCE_GAP_CAP_SECONDS = 6.0;
const DEFAULT_TOUCH_MARGIN_SECONDS = 5.0;

const CHAPTER_QUOTED_PATTERN = "[\"“”„'](ad|ads|sponsor|werbung)[\"“”„']";
const CHAPTER_COMBINED_REJECT_PATTERN = "\\b(intro|introduction|outro|conclusion|fazit|begrüßung)\\b";
const SPONSOR_CHAPTER_PATTERNS = [
  "^(sponsor|sponsored|sponsorship|sponsors|werbung|anzeige|werbepartner|ad|ad read|ad break|paid promotion)$",
  "\\b(sponsored by|sponsor break|sponsor segment|sponsor spot|ad read|ad break|ad spot|word from our sponsor|today'?s sponsor|video sponsor|thanks to our sponsor|thank you to our sponsor|unser sponsor|heutiger sponsor|sponsor des videos|präsentiert von|unterstützt von|bezahlte werbung|werbepartner|paid promotion)\\b",
  "[\\(\\[\\|\\-–—:]\\s*(sponsor|sponsored|sponsorship|werbung|anzeige|ad|ad read|ad break)\\s*[\\)\\]]?$",
  "^(sponsor|sponsored|sponsorship|werbung|anzeige|ad|ad read|ad break)\\s*[\\|\\-–—:]",
  "^[\\w .&+'-]{1,28}\\s+(sponsor|sponsorship|ad read|ad break|werbung|anzeige)$",
];

function compileSinglePythonPattern(pattern) {
  const unicodePattern = pattern.split("\\b").join(UNICODE_WORD_BOUNDARY).split("\\w").join("\\p{L}\\p{N}_");
  return new RegExp(unicodePattern, "u");
}

const CHAPTER_QUOTED_REGEX = compileSinglePythonPattern(CHAPTER_QUOTED_PATTERN);
const CHAPTER_COMBINED_REJECT_REGEX = compileSinglePythonPattern(CHAPTER_COMBINED_REJECT_PATTERN);
const SPONSOR_CHAPTER_REGEXES = SPONSOR_CHAPTER_PATTERNS.map(compileSinglePythonPattern);

function normalizeChapterTitle(title) {
  let cleaned = normalizeCaptionText(String(title || "")).toLowerCase();
  cleaned = cleaned.split("\u2019").join("'").split("\u2018").join("'");
  return cleaned.trim();
}

function isSponsorChapterTitle(title) {
  const cleaned = normalizeChapterTitle(title);
  if (!cleaned || cleaned.length > MAX_CHAPTER_TITLE_LENGTH) {
    return false;
  }
  if (CHAPTER_QUOTED_REGEX.test(cleaned)) {
    return false;
  }
  if (CHAPTER_COMBINED_REJECT_REGEX.test(cleaned)) {
    return false;
  }
  for (const regex of SPONSOR_CHAPTER_REGEXES) {
    if (regex.test(cleaned)) {
      return true;
    }
  }
  return false;
}

function sponsorSegmentsFromChapters(chapters, snippets, endOffsetSeconds) {
  if (!Array.isArray(chapters) || chapters.length === 0) {
    return [];
  }
  const offset = typeof endOffsetSeconds === "number" ? endOffsetSeconds : DEFAULT_CHAPTER_END_OFFSET_SECONDS;
  const segments = [];
  for (const chapter of chapters) {
    if (!chapter || typeof chapter !== "object") {
      continue;
    }
    if (!isSponsorChapterTitle(chapter.title || "")) {
      continue;
    }
    const start = Number(chapter.start);
    const end = Number(chapter.end);
    const duration = end - start;
    if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || duration < MIN_CHAPTER_SECONDS || duration > MAX_CHAPTER_SECONDS) {
      continue;
    }

    let adjustedEnd = end;
    if (Array.isArray(snippets) && snippets.length > 0 && DEFAULT_SILENCE_GAP_CAP_SECONDS > 0) {
      let lastInsideEnd = null;
      for (const snippet of snippets) {
        const snipStart = Number(snippet.start);
        if (snipStart >= start - 2.0 && snipStart < end) {
          const snipEnd = cappedSnippetEnd(snippet, MAX_SNIPPET_DURATION_SECONDS);
          if (lastInsideEnd === null || snipEnd > lastInsideEnd) {
            lastInsideEnd = snipEnd;
          }
        }
      }
      if (lastInsideEnd !== null && end - lastInsideEnd > DEFAULT_SILENCE_GAP_CAP_SECONDS) {
        adjustedEnd = Math.min(adjustedEnd, lastInsideEnd);
      }
    }

    if (offset > 0) {
      adjustedEnd = Math.max(start, adjustedEnd - offset);
    }
    if (adjustedEnd - start < MIN_CHAPTER_SECONDS) {
      continue;
    }
    segments.push({ start: start, end: adjustedEnd });
  }
  segments.sort(function (first, second) {
    return first.start - second.start;
  });
  return segments;
}

function mergeChapterAndDetectedSegments(chapterSegments, detectedSegments, touchMarginSeconds) {
  if (!Array.isArray(chapterSegments) || chapterSegments.length === 0) {
    return Array.isArray(detectedSegments) ? detectedSegments.slice() : [];
  }
  const margin = typeof touchMarginSeconds === "number" ? touchMarginSeconds : DEFAULT_TOUCH_MARGIN_SECONDS;
  const combined = [];
  for (const chSeg of chapterSegments) {
    combined.push({ start: chSeg.start, end: chSeg.end });
  }
  for (const det of detectedSegments || []) {
    let touchesChapter = false;
    for (const chSeg of chapterSegments) {
      if (det.start <= chSeg.end + margin && chSeg.start <= det.end + margin) {
        touchesChapter = true;
        break;
      }
    }
    if (!touchesChapter) {
      combined.push({ start: det.start, end: det.end });
    }
  }
  return mergeSegments(combined);
}

// ---------- Extra features (same as backend/extra_features.py) ----------
const EXTRA_FEATURE_NAMES = [
  "pos_rel",
  "pos_early",
  "pos_mid",
  "pos_late_end",
  "prox_after_intro",
  "prox_before_cta",
  "between_intro_and_cta",
  "in_sponsor_chapter",
];
const ANCHOR_PROXIMITY_WINDOW_SECONDS = 150.0;
const ANCHOR_TOLERANCE_SECONDS = 4.0;
const BRACKET_INTRO_LEAD_SECONDS = 2.0;
const CTA_CLUSTER_MAX_GAP_SECONDS = 10.0;
const MIN_TRANSITION_AFTER_INTRO_SECONDS = 4.0;

function effectiveVideoDuration(snippets, videoDuration, chapters) {
  let duration = 1.0;
  if (typeof videoDuration === "number" && Number.isFinite(videoDuration) && videoDuration > duration) {
    duration = videoDuration;
  }
  if (Array.isArray(chapters)) {
    for (const chapter of chapters) {
      const endVal = Number(chapter && chapter.end);
      if (Number.isFinite(endVal) && endVal > duration) {
        duration = endVal;
      }
    }
  }
  if (Array.isArray(snippets)) {
    for (const snippet of snippets) {
      const endVal = cappedSnippetEnd(snippet, MAX_SNIPPET_DURATION_SECONDS);
      if (endVal > duration) {
        duration = endVal;
      }
    }
  }
  return duration;
}

function snippetMidpoint(snippet) {
  const start = Number(snippet.start);
  const end = cappedSnippetEnd(snippet, MAX_SNIPPET_DURATION_SECONDS);
  return start + (end - start) / 2.0;
}

function buildIntroCtaBrackets(introTimes, ctaTimes) {
  const brackets = [];
  for (const intro of introTimes) {
    const introStart = intro[0];
    let bestCta = null;
    for (const cta of ctaTimes) {
      if (cta[0] >= introStart && cta[0] - introStart <= ANCHOR_PROXIMITY_WINDOW_SECONDS) {
        bestCta = cta;
        break;
      }
    }
    if (bestCta !== null) {
      brackets.push([Math.max(0.0, introStart - BRACKET_INTRO_LEAD_SECONDS), bestCta[1]]);
    }
  }
  return brackets;
}

function sponsorChapterIntervals(chapters) {
  const intervals = [];
  if (!Array.isArray(chapters)) {
    return intervals;
  }
  for (const chapter of chapters) {
    if (!chapter || typeof chapter !== "object") {
      continue;
    }
    const start = Number(chapter.start);
    const end = Number(chapter.end);
    if (Number.isFinite(start) && Number.isFinite(end) && start >= 0 && end > start && isSponsorChapterTitle(chapter.title || "")) {
      intervals.push([start, end]);
    }
  }
  return intervals;
}

function introClosingTimes(introTimes, ctaTimes, transitionTimes) {
  const closings = [];
  for (const intro of introTimes) {
    const introStart = intro[0];
    let ctaClosing = null;
    for (const cta of ctaTimes) {
      const ctaStart = cta[0];
      const ctaEnd = cta[1];
      if (ctaStart < introStart) {
        continue;
      }
      if (ctaClosing === null) {
        ctaClosing = ctaEnd;
      } else if (ctaStart - ctaClosing <= CTA_CLUSTER_MAX_GAP_SECONDS) {
        ctaClosing = Math.max(ctaClosing, ctaEnd);
      } else {
        break;
      }
    }
    let closing = ctaClosing;
    for (const transitionStart of transitionTimes) {
      if (transitionStart >= introStart + MIN_TRANSITION_AFTER_INTRO_SECONDS) {
        if (closing === null || transitionStart < closing) {
          closing = transitionStart;
        }
        break;
      }
    }
    closings.push(closing);
  }
  return closings;
}

function buildGatedIntroCtaBrackets(introTimes, ctaTimes, closings) {
  const brackets = [];
  for (let i = 0; i < introTimes.length; i += 1) {
    const introStart = introTimes[i][0];
    const closing = closings[i];
    let bestCta = null;
    for (const cta of ctaTimes) {
      if (cta[0] >= introStart && cta[0] - introStart <= ANCHOR_PROXIMITY_WINDOW_SECONDS) {
        if (closing !== null && cta[0] > closing) {
          break;
        }
        bestCta = cta;
        break;
      }
    }
    if (bestCta !== null) {
      let bracketEnd = bestCta[1];
      if (closing !== null) {
        bracketEnd = Math.min(bracketEnd, closing);
      }
      brackets.push([Math.max(0.0, introStart - BRACKET_INTRO_LEAD_SECONDS), bracketEnd]);
    }
  }
  return brackets;
}

function computeExtraFeatures(snippets, anchorHits, chapters, videoDuration, causal, proxMode, transitionIndices) {
  if (!Array.isArray(snippets) || snippets.length === 0) {
    return [];
  }
  const isCausal = Boolean(causal);
  const mode = proxMode || "v8";
  const duration = effectiveVideoDuration(snippets, videoDuration, chapters);
  const introTimes = anchorTimes(snippets, anchorHits, "intro");
  const ctaTimes = anchorTimes(snippets, anchorHits, "cta");
  let brackets = buildIntroCtaBrackets(introTimes, ctaTimes);
  const chapterIntervals = sponsorChapterIntervals(chapters);
  let closings = new Array(introTimes.length).fill(null);
  if (mode === "gated") {
    const transitionTimes = [];
    for (const idx of transitionIndices || []) {
      transitionTimes.push(Number(snippets[idx].start));
    }
    transitionTimes.sort(function (a, b) {
      return a - b;
    });
    closings = introClosingTimes(introTimes, ctaTimes, transitionTimes);
    brackets = buildGatedIntroCtaBrackets(introTimes, ctaTimes, closings);
  }

  const rows = [];
  for (const snippet of snippets) {
    const midpoint = snippetMidpoint(snippet);
    let relPos = midpoint / duration;
    if (relPos < 0.0) {
      relPos = 0.0;
    } else if (relPos > 1.0) {
      relPos = 1.0;
    }

    const posEarly = relPos < 0.25 ? 1.0 : 0.0;
    const posMid = relPos >= 0.25 && relPos < 0.75 ? 1.0 : 0.0;
    const posLateEnd = relPos >= 0.92 ? 1.0 : 0.0;

    let proxAfterIntro = 0.0;
    if (!isCausal && mode !== "off") {
      for (let introIdx = 0; introIdx < introTimes.length; introIdx += 1) {
        const introStart = introTimes[introIdx][0];
        const closing = closings[introIdx];
        if (closing !== null && midpoint > closing) {
          continue;
        }
        if (introStart <= midpoint + ANCHOR_TOLERANCE_SECONDS) {
          const gap = Math.max(0.0, midpoint - introStart);
          if (gap <= ANCHOR_PROXIMITY_WINDOW_SECONDS) {
            const score = 1.0 - gap / ANCHOR_PROXIMITY_WINDOW_SECONDS;
            if (score > proxAfterIntro) {
              proxAfterIntro = score;
            }
          }
        }
      }
    }

    let proxBeforeCta = 0.0;
    for (const cta of ctaTimes) {
      const ctaEnd = cta[1];
      if (ctaEnd >= midpoint - ANCHOR_TOLERANCE_SECONDS) {
        const gap = Math.max(0.0, ctaEnd - midpoint);
        if (gap <= ANCHOR_PROXIMITY_WINDOW_SECONDS) {
          const score = 1.0 - gap / ANCHOR_PROXIMITY_WINDOW_SECONDS;
          if (score > proxBeforeCta) {
            proxBeforeCta = score;
          }
        }
      }
    }

    let betweenIntroAndCta = 0.0;
    if (!isCausal) {
      for (const bracket of brackets) {
        if (midpoint >= bracket[0] && midpoint <= bracket[1]) {
          betweenIntroAndCta = 1.0;
          break;
        }
      }
    }

    let inSponsorChapter = 0.0;
    for (const interval of chapterIntervals) {
      if (midpoint >= interval[0] && midpoint < interval[1]) {
        inSponsorChapter = 1.0;
        break;
      }
    }

    rows.push([
      relPos,
      posEarly,
      posMid,
      posLateEnd,
      proxAfterIntro,
      proxBeforeCta,
      betweenIntroAndCta,
      inSponsorChapter,
    ]);
  }
  return rows;
}

// ---------- 2-State HMM + Viterbi decoder (same as backend/hmm_decoder.py) ----------
const HMM_PROBABILITY_EPSILON = 1e-6;
const HMM_DEFAULT_MAX_GAP_SECONDS = 15.0;
const HMM_MIN_LEARNED_SEGMENT_SECONDS = 10.0;

function viterbiDecodeStates(snippets, sponsorProbabilities, hmmParams) {
  const count = snippets.length;
  if (count === 0) {
    return [];
  }
  const logInit = hmmParams.log_init;
  const logTrans = hmmParams.log_trans;
  const emissionScale = typeof hmmParams.emission_scale === "number" ? hmmParams.emission_scale : 1.0;
  const priorOffset = typeof hmmParams.prior_offset === "number" ? hmmParams.prior_offset : 0.0;
  const maxGapSeconds = typeof hmmParams.max_gap_seconds === "number" ? hmmParams.max_gap_seconds : HMM_DEFAULT_MAX_GAP_SECONDS;

  function emit(prob) {
    let p = Number(prob);
    if (p < HMM_PROBABILITY_EPSILON) {
      p = HMM_PROBABILITY_EPSILON;
    } else if (p > 1.0 - HMM_PROBABILITY_EPSILON) {
      p = 1.0 - HMM_PROBABILITY_EPSILON;
    }
    return [emissionScale * Math.log(1.0 - p), emissionScale * Math.log(p) - priorOffset];
  }

  const backpointers = new Array(count);
  for (let i = 0; i < count; i += 1) {
    backpointers[i] = [0, 0];
  }
  const firstEmit = emit(sponsorProbabilities[0]);
  let prev0 = logInit[0] + firstEmit[0];
  let prev1 = logInit[1] + firstEmit[1];

  for (let t = 1; t < count; t += 1) {
    const prevEnd = cappedSnippetEnd(snippets[t - 1], MAX_SNIPPET_DURATION_SECONDS);
    const gap = Number(snippets[t].start) - prevEnd;
    const em = emit(sponsorProbabilities[t]);
    let curr0;
    let curr1;

    if (gap > maxGapSeconds) {
      const bestPrev = prev0 >= prev1 ? 0 : 1;
      const bestVal = bestPrev === 0 ? prev0 : prev1;
      backpointers[t][0] = bestPrev;
      backpointers[t][1] = bestPrev;
      curr0 = bestVal + logInit[0] + em[0];
      curr1 = bestVal + logInit[1] + em[1];
    } else {
      const cand00 = prev0 + logTrans[0][0];
      const cand10 = prev1 + logTrans[1][0];
      if (cand00 >= cand10) {
        curr0 = cand00 + em[0];
        backpointers[t][0] = 0;
      } else {
        curr0 = cand10 + em[0];
        backpointers[t][0] = 1;
      }

      const cand01 = prev0 + logTrans[0][1];
      const cand11 = prev1 + logTrans[1][1];
      if (cand01 >= cand11) {
        curr1 = cand01 + em[1];
        backpointers[t][1] = 0;
      } else {
        curr1 = cand11 + em[1];
        backpointers[t][1] = 1;
      }
    }
    prev0 = curr0;
    prev1 = curr1;
  }

  const states = new Array(count);
  states[count - 1] = prev0 >= prev1 ? 0 : 1;
  for (let t = count - 1; t > 0; t -= 1) {
    states[t - 1] = backpointers[t][states[t]];
  }
  return states;
}

function viterbiDecodeSegments(snippets, sponsorProbabilities, hmmParams, options) {
  if (!Array.isArray(snippets) || snippets.length === 0) {
    return [];
  }
  const opts = options || {};
  const endOffset = typeof opts.endOffsetSeconds === "number" ? opts.endOffsetSeconds : 1.0;
  const maxSnippetDuration =
    typeof opts.maxSnippetDuration === "number" ? opts.maxSnippetDuration : MAX_SNIPPET_DURATION_SECONDS;
  const rightEdgeScoreFn = typeof opts.rightEdgeScoreFn === "function" ? opts.rightEdgeScoreFn : null;
  const rightTrimThreshold = typeof opts.rightTrimThreshold === "number" ? opts.rightTrimThreshold : 0.0;
  const rightTrimMaxSteps = typeof opts.rightTrimMaxSteps === "number" ? opts.rightTrimMaxSteps : 2;

  const states = viterbiDecodeStates(snippets, sponsorProbabilities, hmmParams);
  const minSegmentSeconds =
    typeof hmmParams.min_segment_seconds === "number" ? hmmParams.min_segment_seconds : HMM_MIN_LEARNED_SEGMENT_SECONDS;
  const maxGapSeconds =
    typeof hmmParams.max_gap_seconds === "number" ? hmmParams.max_gap_seconds : HMM_DEFAULT_MAX_GAP_SECONDS;

  const runs = [];
  let currentRun = [];
  for (let index = 0; index < states.length; index += 1) {
    if (states[index] === 1) {
      if (currentRun.length > 0) {
        const prevEnd = cappedSnippetEnd(snippets[currentRun[currentRun.length - 1]], maxSnippetDuration);
        const gap = Number(snippets[index].start) - prevEnd;
        if (gap > maxGapSeconds) {
          runs.push(currentRun);
          currentRun = [index];
        } else {
          currentRun.push(index);
        }
      } else {
        currentRun = [index];
      }
    } else if (currentRun.length > 0) {
      runs.push(currentRun);
      currentRun = [];
    }
  }
  if (currentRun.length > 0) {
    runs.push(currentRun);
  }

  const segments = [];
  for (const run of runs) {
    let endPos = run.length - 1;
    if (rightEdgeScoreFn !== null && rightTrimThreshold > 0) {
      let steps = 0;
      while (endPos > 0 && steps < rightTrimMaxSteps) {
        if (rightEdgeScoreFn(run[endPos]) < rightTrimThreshold) {
          endPos -= 1;
          steps += 1;
        } else {
          break;
        }
      }
    }
    const start = Number(snippets[run[0]].start);
    const rawEnd = cappedSnippetEnd(snippets[run[endPos]], maxSnippetDuration);
    const end = endOffset > 0 ? Math.max(start, rawEnd - endOffset) : rawEnd;
    if (end - start < minSegmentSeconds) {
      continue;
    }
    segments.push({ start: start, end: end });
  }
  return segments;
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

const EARLY_SEGMENT_START_SECONDS = 30;
const TRANSITION_MIN_OFFSET_SECONDS = 5;
const NON_SPEECH_MARKERS = new Set(["music", "musik", "applause", "laughter"]);

function isNonSpeechSnippet(snippet) {
  const normalized = normalizeText(snippet.text);
  return normalized === "" || NON_SPEECH_MARKERS.has(normalized);
}

function capSegmentsAfterCta(
  snippets,
  segments,
  anchorHits,
  maxAfterCtaSeconds,
  maxAfterCtaEarlySeconds,
  transitionIndices,
  transitionCut,
  earlyPauseCutSeconds
) {
  const ctaTimes = anchorTimes(snippets, anchorHits, "cta");
  const transitionTimes = [];
  for (const idx of transitionIndices || []) {
    transitionTimes.push(Number(snippets[idx].start));
  }
  transitionTimes.sort(function (a, b) {
    return a - b;
  });
  const cutMode = transitionCut || "off";

  const result = [];
  for (const segment of segments) {
    const start = segment.start;
    let end = segment.end;
    const isEarly = start < EARLY_SEGMENT_START_SECONDS;
    let lastCtaEnd = null;
    for (const cta of ctaTimes) {
      if (start - 2.0 <= cta[0] && cta[0] <= end) {
        lastCtaEnd = cta[1];
      }
    }

    if (lastCtaEnd !== null && typeof maxAfterCtaSeconds === "number") {
      let allowed = maxAfterCtaSeconds;
      if (isEarly && typeof maxAfterCtaEarlySeconds === "number") {
        allowed = maxAfterCtaEarlySeconds;
      }
      end = Math.min(end, lastCtaEnd + allowed);
    }

    if (cutMode === "all" || (cutMode === "early" && isEarly)) {
      let earliestCut = start + TRANSITION_MIN_OFFSET_SECONDS;
      if (lastCtaEnd !== null) {
        earliestCut = Math.max(earliestCut, lastCtaEnd);
      }
      for (const transitionStart of transitionTimes) {
        if (earliestCut <= transitionStart && transitionStart < end) {
          end = transitionStart;
          break;
        }
      }
    }

    if (isEarly && typeof earlyPauseCutSeconds === "number") {
      const speechSnippets = [];
      for (const snippet of snippets) {
        if (snippet.start < start - 1.0 || snippet.start >= end) {
          continue;
        }
        if (isNonSpeechSnippet(snippet)) {
          continue;
        }
        speechSnippets.push(snippet);
      }
      for (let idx = 0; idx < speechSnippets.length - 1; idx += 1) {
        const prevEnd = cappedSnippetEnd(speechSnippets[idx], MAX_SNIPPET_DURATION_SECONDS);
        const nextStart = Number(speechSnippets[idx + 1].start);
        if (prevEnd < start + ANCHOR_MIN_SEGMENT_SECONDS) {
          continue;
        }
        if (lastCtaEnd !== null && prevEnd < lastCtaEnd) {
          continue;
        }
        if (nextStart - prevEnd >= earlyPauseCutSeconds) {
          end = Math.min(end, prevEnd);
          break;
        }
      }
    }

    if (end - start >= ANCHOR_MIN_SEGMENT_SECONDS) {
      result.push({ start: start, end: end });
    }
  }
  return result;
}

function mlDetectSegments(snippets, model, options) {
  const opts = options || {};
  const chapters = opts.chapters || null;
  const videoDuration = typeof opts.videoDuration === "number" ? opts.videoDuration : null;
  if (!Array.isArray(snippets) || snippets.length === 0 || !model || !model.features) {
    return [];
  }

  const texts = buildSnippetTexts(snippets, model.context_snippets);
  const anchorHits = findAnchorHits(snippets);
  const useExtra = model.use_extra_features === true && model.extra_weights;
  const proxMode = model.prox_after_intro_mode || "v8";
  const transitionCut = model.transition_cut || "off";
  const needTransitions = (useExtra && proxMode === "gated") || transitionCut !== "off";
  const transitionIndices = needTransitions ? findTransitionIndices(snippets) : null;
  const extraRows = useExtra
    ? computeExtraFeatures(snippets, anchorHits, chapters, videoDuration, false, proxMode, transitionIndices)
    : null;
  const causalExtraRows = useExtra
    ? computeExtraFeatures(snippets, anchorHits, chapters, videoDuration, true, proxMode, transitionIndices)
    : null;

  const probabilities = new Array(texts.length);
  for (let index = 0; index < texts.length; index += 1) {
    probabilities[index] = scoreSnippetTextMl(texts[index], model, extraRows ? extraRows[index] : null);
  }

  const maxSnippetDuration =
    typeof model.max_snippet_duration === "number" ? model.max_snippet_duration : MAX_SNIPPET_DURATION_SECONDS;
  const rightLookahead = typeof model.right_lookahead_snippets === "number" ? model.right_lookahead_snippets : 1;
  const effectiveLookahead = Math.min(rightLookahead, model.context_snippets);
  const rightTrimThreshold = typeof model.right_trim_threshold === "number" ? model.right_trim_threshold : 0;
  const rightTrimMaxSteps = typeof model.right_trim_max_steps === "number" ? model.right_trim_max_steps : 2;
  const endOffsetSeconds = typeof model.end_offset_seconds === "number" ? model.end_offset_seconds : 2;

  function scoreRightEdge(snippetIndex) {
    const rightText = buildCausalRightText(snippets, snippetIndex, effectiveLookahead);
    return scoreSnippetTextMl(rightText, model, causalExtraRows ? causalExtraRows[snippetIndex] : null);
  }

  let segments;
  if (model.decoder === "hmm" && model.hmm_params) {
    segments = viterbiDecodeSegments(snippets, probabilities, model.hmm_params, {
      endOffsetSeconds: endOffsetSeconds,
      maxSnippetDuration: maxSnippetDuration,
      rightTrimThreshold: rightTrimThreshold,
      rightTrimMaxSteps: rightTrimMaxSteps,
      rightEdgeScoreFn: scoreRightEdge,
    });
  } else {
    segments = segmentsFromProbabilities(
      snippets,
      probabilities,
      model.threshold,
      model.max_gap_seconds,
      model.min_segment_seconds,
      endOffsetSeconds,
      {
        maxSnippetDuration: maxSnippetDuration,
        rightTrimThreshold: rightTrimThreshold,
        rightTrimMaxSteps: rightTrimMaxSteps,
        rightEdgeScoreFn: scoreRightEdge,
      }
    );
    if (model.decoder !== "plain" && model.use_anchor_boundaries === true) {
      segments = adjustSegmentsWithAnchors(snippets, segments, anchorHits);
    }
  }

  const hasCtaCap = typeof model.cta_cap_seconds === "number";
  const hasEarlyPauseCut = typeof model.early_pause_cut_seconds === "number";
  if (hasCtaCap || transitionCut !== "off" || hasEarlyPauseCut) {
    segments = capSegmentsAfterCta(
      snippets,
      segments,
      anchorHits,
      hasCtaCap ? model.cta_cap_seconds : null,
      typeof model.cta_cap_early_seconds === "number" ? model.cta_cap_early_seconds : null,
      transitionIndices,
      transitionCut,
      hasEarlyPauseCut ? model.early_pause_cut_seconds : null
    );
  }

  if (model.use_chapters === true && Array.isArray(chapters) && chapters.length > 0) {
    const chOffset =
      typeof model.chapter_end_offset === "number" ? model.chapter_end_offset : DEFAULT_CHAPTER_END_OFFSET_SECONDS;
    const chSegs = sponsorSegmentsFromChapters(chapters, snippets, chOffset);
    segments = mergeChapterAndDetectedSegments(chSegs, segments);
  }
  return segments;
}

function selectMethodForLanguage(language) {
  if (language === "en") {
    return "ml";
  }
  if (language === "de") {
    return GERMAN_DETECTION_ENABLED ? "ml_de" : "unsupported_de";
  }
  return "keyword";
}

function detectSegmentsLocal(snippets, language, mlModels, options) {
  const chosen = selectMethodForLanguage(language);
  if (chosen === "unsupported_de") {
    return {
      method: null,
      segments: [],
      unsupportedLanguage: "de",
    };
  }
  const enModel = mlModels && mlModels.features ? mlModels : mlModels ? mlModels.en : null;
  const deModel = mlModels && !mlModels.features ? mlModels.de : null;

  if (chosen === "ml" && enModel && enModel.features) {
    return {
      method: enModel.method || ML_DEFAULT_METHOD_NAME,
      segments: mlDetectSegments(snippets, enModel, options),
    };
  }
  if (chosen === "ml_de" && deModel && deModel.features) {
    return {
      method: deModel.method || ML_DE_DEFAULT_METHOD_NAME,
      segments: mlDetectSegments(snippets, deModel, options),
    };
  }
  return {
    method: KEYWORD_METHOD_NAME,
    segments: keywordDetectSegments(snippets, options),
  };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    KEYWORD_METHOD_NAME,
    ML_DEFAULT_METHOD_NAME,
    ML_DE_DEFAULT_METHOD_NAME,
    GERMAN_DETECTION_ENABLED,
    MAX_SNIPPET_DURATION_SECONDS,
    SPONSOR_KEYWORDS,
    SPONSOR_CHAPTER_PATTERNS,
    EXTRA_FEATURE_NAMES,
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
    findTransitionIndices,
    adjustSegmentsWithAnchors,
    capSegmentsAfterCta,
    INTRO_PATTERNS,
    CTA_PATTERNS,
    WEAK_PATTERNS,
    TRANSITION_PATTERNS,
    keywordDetectSegments,
    buildSnippetTexts,
    buildCausalRightText,
    tokenizeLikeSklearn,
    scoreSnippetTextMl,
    normalizeChapterTitle,
    isSponsorChapterTitle,
    sponsorSegmentsFromChapters,
    mergeChapterAndDetectedSegments,
    effectiveVideoDuration,
    computeExtraFeatures,
    viterbiDecodeStates,
    viterbiDecodeSegments,
    mlDetectSegments,
    selectMethodForLanguage,
    detectSegmentsLocal,
  };
}
