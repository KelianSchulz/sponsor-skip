// In-browser sponsor detection: ports keyword-v6 and ml-v6 (TF-IDF + LogReg)
// plus shared segment_merging logic from the Python backend.

const KEYWORD_DETECTOR_VERSION = 6;
const KEYWORD_METHOD_NAME = "keyword-v" + KEYWORD_DETECTOR_VERSION;
const ML_DEFAULT_METHOD_NAME = "ml-v6";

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

const INTRO_KEYWORDS = [
  // English
  "sponsored by",
  "sponsor of this video",
  "today's sponsor",
  "thanks to our sponsor",
  "brought to you by",
  "thank you to",
  // German
  "sponsert",
  "unser sponsor",
  "unser heutiger sponsor",
  "sponsor dieses videos",
  "unterstützt von",
  "präsentiert von",
  "werbepartner",
  "in kooperation mit",
];

const CTA_KEYWORDS = [
  // English
  "promo code",
  "use code",
  "use my link",
  "link in the description",
  "% off",
  "percent off",
  "free trial",
  ".com/",
  "for sponsoring",
  // German
  "sponsern",
  "rabattcode",
  "gutscheincode",
  "mit dem code",
  "mit meinem code",
  "prozent rabatt",
  "link in der beschreibung",
  "link ist in der beschreibung",
  "link findet ihr in der beschreibung",
  "link in der videobeschreibung",
  "link unten in der beschreibung",
  "werbung ende",
  "end of advertisement",
];

const EXPLICIT_STOP_PHRASES = [
  "werbung ende",
  "end of advertisement",
];

// Unicode word boundaries matching Python's default (?u)\b...\b so "werbung"
// does not match "Bewerbungsgespräch" and "discount" does not match "Discounter".
const WEAK_KEYWORD_PATTERNS = [
  /(?<![\p{L}\p{N}_])sponsor(?:ed|ing|s)?(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])discount(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])sign up(?![\p{L}\p{N}_])/u,
  /(?<![\p{L}\p{N}_])werbung(?![\p{L}\p{N}_])/u,
];

const SPONSOR_KEYWORDS = INTRO_KEYWORDS.concat(CTA_KEYWORDS, ["sponsor", "discount", "sign up", "werbung"]);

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

function classifyKeywordSnippet(text) {
  const lowercaseText = String(text || "").toLowerCase();
  for (const phrase of NEGATION_PHRASES) {
    if (lowercaseText.includes(phrase)) {
      return null;
    }
  }
  for (const keyword of CTA_KEYWORDS) {
    if (lowercaseText.includes(keyword)) {
      return "cta";
    }
  }
  for (const keyword of INTRO_KEYWORDS) {
    if (lowercaseText.includes(keyword)) {
      return "intro";
    }
  }
  for (const pattern of WEAK_KEYWORD_PATTERNS) {
    if (pattern.test(lowercaseText)) {
      return "weak";
    }
  }
  return null;
}

function snippetContainsKeyword(text) {
  return classifyKeywordSnippet(text) !== null;
}

function hasExplicitStop(text) {
  const lowercaseText = String(text || "").toLowerCase();
  for (const phrase of EXPLICIT_STOP_PHRASES) {
    if (lowercaseText.includes(phrase)) {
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
  for (const snippet of snippets) {
    const role = classifyKeywordSnippet(snippet.text);
    if (role !== null) {
      labeledHits.push({ snippet: snippet, role: role });
    }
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
      windowParts.push(snippets[windowIndex].text);
    }
    texts.push(windowParts.join(" "));
  }
  return texts;
}

function buildCausalRightText(snippets, index, lookaheadSnippets) {
  const lastIndex = Math.min(snippets.length - 1, index + lookaheadSnippets);
  const windowParts = [];
  for (let windowIndex = index; windowIndex <= lastIndex; windowIndex += 1) {
    windowParts.push(snippets[windowIndex].text);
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

  return segmentsFromProbabilities(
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
