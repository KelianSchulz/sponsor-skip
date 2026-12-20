// In-browser sponsor detection: ports keyword-v5 and ml-v5 (TF-IDF + LogReg)
// plus shared segment_merging logic from the Python backend.

const KEYWORD_DETECTOR_VERSION = 5;
const KEYWORD_METHOD_NAME = "keyword-v" + KEYWORD_DETECTOR_VERSION;

const SPONSOR_KEYWORDS = [
  // English
  "sponsored by",
  "sponsor of this video",
  "today's sponsor",
  "thanks to our sponsor",
  "promo code",
  "use code",
  "link in the description",
  "% off",
  "free trial",
  "sponsor",
  "sign up",
  ".com/",
  "thank you to",
  "use my link",
  "percent off",
  "discount",
  // German
  "sponsert",
  "sponsern",
  "unser sponsor",
  "sponsor dieses videos",
  "unterstützt von",
  "präsentiert von",
  "werbepartner",
  "in kooperation mit",
  "rabattcode",
  "gutscheincode",
  "mit dem code",
  "mit meinem code",
  "prozent rabatt",
  "werbung",
  "link in der beschreibung",
  "link ist in der beschreibung",
  "link findet ihr in der beschreibung",
  "link in der videobeschreibung",
  "link unten in der beschreibung",
];

const KEYWORD_MAX_GAP_SECONDS = 90;
const KEYWORD_MIN_HITS = 1;
const KEYWORD_PADDING_BEFORE_SECONDS = 5;
const KEYWORD_PADDING_AFTER_SECONDS = 15;

// Matches Python's TfidfVectorizer default token_pattern = r"(?u)\b\w\w+\b".
const TOKEN_PATTERN = /[\p{L}\p{N}_]{2,}/gu;

function groupSnippetsIntoClusters(snippets, maxGapSeconds) {
  const clusters = [];
  let currentCluster = [];

  for (const snippet of snippets) {
    if (currentCluster.length === 0) {
      currentCluster.push(snippet);
      continue;
    }

    const previousSnippet = currentCluster[currentCluster.length - 1];
    const previousSnippetEnd = previousSnippet.start + previousSnippet.duration;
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

function clusterToSegment(cluster) {
  const firstSnippet = cluster[0];
  const lastSnippet = cluster[cluster.length - 1];
  return {
    start: firstSnippet.start,
    end: lastSnippet.start + lastSnippet.duration,
  };
}

function segmentsFromProbabilities(
  snippets,
  probabilities,
  threshold,
  maxGapSeconds,
  minSegmentSeconds,
  endOffsetSeconds
) {
  const offset = endOffsetSeconds || 0;
  const sponsorSnippets = [];
  for (let index = 0; index < snippets.length; index += 1) {
    if (probabilities[index] >= threshold) {
      sponsorSnippets.push(snippets[index]);
    }
  }

  const clusters = groupSnippetsIntoClusters(sponsorSnippets, maxGapSeconds);
  const segments = [];
  for (const cluster of clusters) {
    const rawSegment = clusterToSegment(cluster);
    const end = offset > 0 ? Math.max(rawSegment.start, rawSegment.end - offset) : rawSegment.end;
    if (end - rawSegment.start < minSegmentSeconds) {
      continue;
    }
    segments.push({ start: rawSegment.start, end: end });
  }
  return segments;
}

function snippetContainsKeyword(text) {
  const lowercaseText = String(text || "").toLowerCase();
  for (const keyword of SPONSOR_KEYWORDS) {
    if (lowercaseText.includes(keyword)) {
      return true;
    }
  }
  return false;
}

function keywordDetectSegments(snippets) {
  if (!Array.isArray(snippets) || snippets.length === 0) {
    return [];
  }
  const hits = [];
  for (const snippet of snippets) {
    if (snippetContainsKeyword(snippet.text)) {
      hits.push(snippet);
    }
  }
  const clusters = groupSnippetsIntoClusters(hits, KEYWORD_MAX_GAP_SECONDS);

  const segments = [];
  for (const cluster of clusters) {
    if (cluster.length < KEYWORD_MIN_HITS) {
      continue;
    }
    const segment = clusterToSegment(cluster);
    const start = Math.max(0, segment.start - KEYWORD_PADDING_BEFORE_SECONDS);
    const end = segment.end + KEYWORD_PADDING_AFTER_SECONDS;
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
  return segmentsFromProbabilities(
    snippets,
    probabilities,
    model.threshold,
    model.max_gap_seconds,
    model.min_segment_seconds,
    model.end_offset_seconds
  );
}

function selectMethodForLanguage(language) {
  return language === "en" ? "ml" : "keyword";
}

function detectSegmentsLocal(snippets, language, mlModel) {
  const chosen = selectMethodForLanguage(language);
  if (chosen === "ml" && mlModel && mlModel.features) {
    return {
      method: mlModel.method || "ml-v5",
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
    SPONSOR_KEYWORDS,
    groupSnippetsIntoClusters,
    clusterToSegment,
    segmentsFromProbabilities,
    snippetContainsKeyword,
    keywordDetectSegments,
    buildSnippetTexts,
    tokenizeLikeSklearn,
    scoreSnippetTextMl,
    mlDetectSegments,
    selectMethodForLanguage,
    detectSegmentsLocal,
  };
}
