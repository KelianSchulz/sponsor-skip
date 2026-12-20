"""One text clean-up for every caption source, used before the context window and the model.

Why: the external training data (17 % of its snippets) contains undecoded HTML
entities like "&nbsp;", so the TF-IDF model learned word pairs such as "nbsp your"
that browser captions never contain. Training and detection both call this, in
Python and in extension/detector.js (normalizeCaptionText), so both sides see the
same words.

Only the entities YouTube captions really use are decoded (same list in
JavaScript), so Python and the browser give exactly the same text.
"""

import re

NAMED_ENTITIES = {
    "&nbsp;": " ",
    "&amp;": "&",
    "&lt;": "<",
    "&gt;": ">",
    "&quot;": '"',
    "&apos;": "'",
}
DECIMAL_ENTITY_PATTERN = re.compile(r"&#(\d+);")
HEX_ENTITY_PATTERN = re.compile(r"&#x([0-9a-fA-F]+);")
SPACES_PATTERN = re.compile(r"\s+")


def decode_entity_number(number_text, base):
    code = int(number_text, base)
    if code <= 0 or code > 0x10FFFF:
        return ""
    return chr(code)


def normalize_caption_text(text):
    """Decode HTML entities (also double-escaped "&amp;#39;"), turn no-break spaces into spaces, collapse whitespace."""
    normalized = text
    # Twice: "&amp;#39;" becomes "&#39;" in the first round and "'" in the second.
    for _round in range(2):
        for entity, replacement in NAMED_ENTITIES.items():
            normalized = normalized.replace(entity, replacement)
        normalized = DECIMAL_ENTITY_PATTERN.sub(lambda match: decode_entity_number(match.group(1), 10), normalized)
        normalized = HEX_ENTITY_PATTERN.sub(lambda match: decode_entity_number(match.group(1), 16), normalized)
    normalized = normalized.replace("\xa0", " ")
    normalized = SPACES_PATTERN.sub(" ", normalized)
    return normalized.strip()
