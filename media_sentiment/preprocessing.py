"""Unicode-aware, configurable text preprocessing and input validation."""
from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
TAG_RE = re.compile(r"<[^>]+>")
STEAM_MARKUP_RE = re.compile(r"\[/?(?:h[1-6]|b|i|u|url|list|quote|spoiler|strike|code|hr|table|tr|td|th|img|noparse)[^\]]*\]", re.I)
WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|[!?]+|[\U0001F300-\U0001FAFF☀-➿]", re.U)
LETTER_RE = re.compile(r"[^\W\d_]", re.U)
CLAUSE_END_RE = re.compile(r"^[!?]+$")

NEGATORS = {"not", "no", "never", "n't", "cannot", "without", "hardly", "neither", "nor", "isn't", "wasn't",
            "don't", "doesn't", "didn't", "can't", "couldn't", "won't", "wouldn't", "shouldn't", "aren't",
            "weren't", "haven't", "hasn't", "hadn't", "isnt", "wasnt", "dont", "doesnt", "didnt", "cant"}

COMMON_EN = {"the", "and", "is", "it", "to", "of", "a", "i", "this", "that", "in", "for", "was", "but", "with",
             "game", "are", "you", "have", "not", "on", "be", "so", "as", "my", "very", "good", "bad", "play"}

# status codes used across the app
OK = "ok"
EMPTY = "empty"
NO_LETTERS = "no_letters"
UNKNOWN_VOCAB = "unknown_vocabulary"
TOO_SHORT = "too_short"
STATUS_MESSAGES = {
    OK: "Input is processable.",
    EMPTY: "The review is empty.",
    NO_LETTERS: "The review contains no letters (only punctuation, numbers or symbols).",
    UNKNOWN_VOCAB: "None of the words are in the model vocabulary, so no prediction can be made.",
    TOO_SHORT: "The review is too short to classify meaningfully.",
}


@dataclass(frozen=True)
class PreprocessConfig:
    lowercase: bool = True
    strip_urls: bool = True
    strip_html: bool = True
    mark_negation: bool = True
    keep_emoji: bool = True
    keep_exclaim: bool = True
    max_chars: int = 5_000
    negation_window: int = 3


DEFAULT_CONFIG = PreprocessConfig()


def normalise_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("​", "").replace("﻿", "")


def strip_markup(text: str, cfg: PreprocessConfig = DEFAULT_CONFIG) -> str:
    text = html.unescape(text)
    if cfg.strip_html:
        text = STEAM_MARKUP_RE.sub(" ", text)
        text = TAG_RE.sub(" ", text)
    if cfg.strip_urls:
        text = URL_RE.sub(" ", text)
    return text


def has_letters(text: object) -> bool:
    return isinstance(text, str) and bool(LETTER_RE.search(text))


def assess_text(text: object, min_letters: int = 2) -> str:
    """Cheap pre-model validity check. Returns a status code (OK if processable)."""
    if not isinstance(text, str) or not text.strip():
        return EMPTY
    letters = LETTER_RE.findall(strip_markup(text))
    if not letters:
        return NO_LETTERS
    if len(letters) < min_letters:
        return TOO_SHORT
    return OK


def clean_text(text: object, cfg: PreprocessConfig = DEFAULT_CONFIG) -> str:
    """Normalise a review into space-separated tokens.

    Negation handling: tokens within `negation_window` words after a negator (and before
    clause-ending punctuation) are prefixed with ``not_`` so the classifier can learn
    "not_good" separately from "good". Stop words are NOT removed (negators/intensifiers carry sentiment).
    """
    if not isinstance(text, str):
        return ""
    text = normalise_unicode(text)[: cfg.max_chars]
    text = strip_markup(text, cfg)
    if cfg.lowercase:
        text = text.lower()
    text = re.sub(r"\bn['’]t\b", " not", text) if "n't" in text else text
    # keep clause boundaries so negation does not leak across them
    text = re.sub(r"[.;:,()\[\]\n]+", " | ", text)
    tokens = []
    remaining = 0
    for tok in re.findall(r"\||" + WORD_RE.pattern, text, flags=re.U):
        if tok == "|":
            remaining = 0
            continue
        is_emoji = not LETTER_RE.match(tok) and not CLAUSE_END_RE.match(tok)
        if is_emoji and not cfg.keep_emoji:
            continue
        if CLAUSE_END_RE.match(tok):
            remaining = 0
            if cfg.keep_exclaim:
                tokens.append("!" if "!" in tok else "?")
            continue
        base = tok.replace("’", "'")
        if base in NEGATORS or base.endswith("n't"):
            remaining = cfg.negation_window
            tokens.append(base)
            continue
        if cfg.mark_negation and remaining > 0 and not is_emoji:
            tokens.append("not_" + base)
            remaining -= 1
        else:
            tokens.append(base)
    return " ".join(tokens)


def normalised_key(text: object) -> str:
    """Aggressive normalisation used ONLY for duplicate detection."""
    if not isinstance(text, str):
        return ""
    t = normalise_unicode(strip_markup(text)).lower()
    return re.sub(r"[\W_]+", " ", t, flags=re.U).strip()


def guess_language(text: str) -> str:
    """Very coarse heuristic: 'en' (Latin script + English function words), 'cyrillic', 'cjk', 'other_latin', 'unknown'.

    This is NOT a validated language identifier; it exists for dataset summaries and a warning in the UI.
    """
    if not has_letters(text):
        return "unknown"
    letters = LETTER_RE.findall(text)
    cyr = sum("Ѐ" <= c <= "ӿ" for c in letters)
    cjk = sum("぀" <= c <= "鿿" or "가" <= c <= "힯" for c in letters)
    if cyr / len(letters) > 0.5:
        return "cyrillic"
    if cjk / len(letters) > 0.3:
        return "cjk"
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return "other_latin"
    hits = sum(w in COMMON_EN for w in words) / len(words)
    return "en" if hits >= 0.15 else "other_latin"
