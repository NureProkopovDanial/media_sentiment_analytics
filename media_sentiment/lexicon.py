"""Sentiment scorer for aspect-level analysis.

Uses `vaderSentiment` when installed. Otherwise falls back to a small built-in, rule-based lexicon scorer
(negation, intensifiers, game/media vocabulary). The fallback is a transparent heuristic with NO validated accuracy.
`scorer.name` always states which engine produced the scores.
"""
from __future__ import annotations

import math
import re
from typing import Protocol

POS = {"amazing": 3, "fantastic": 3, "stunning": 3, "excellent": 3, "superb": 3, "brilliant": 3, "gorgeous": 3,
       "masterpiece": 4, "flawless": 3, "outstanding": 3, "phenomenal": 3, "perfect": 3, "beautiful": 2.5,
       "great": 2.5, "good": 2, "love": 3, "loved": 3, "enjoy": 2, "enjoyed": 2, "enjoyable": 2, "fun": 2,
       "satisfying": 2, "polished": 2, "smooth": 2, "solid": 1.5, "impressive": 2.5, "immersive": 2,
       "engaging": 2, "gripping": 2.5, "fluid": 2, "responsive": 2, "intuitive": 2, "clean": 1.5, "stable": 2,
       "fast": 1.5, "recommend": 2, "recommended": 2, "worth": 2, "fair": 1.5, "cheap": 0.5, "clever": 2,
       "creative": 2, "memorable": 2, "charming": 2, "delightful": 2.5, "epic": 2.5, "nice": 2, "best": 3,
       "awesome": 3, "incredible": 3, "wonderful": 3, "top": 1.5, "crisp": 2, "balanced": 1.5, "rewarding": 2,
       "addictive": 2, "refreshing": 2, "hooked": 2, "compelling": 2.5, "emotional": 1, "deep": 1.5,
       "optimized": 2, "optimization": 1}
NEG = {"terrible": -3, "awful": -3, "horrible": -3, "bad": -2, "worst": -3.5, "boring": -2.5, "dull": -2,
       "broken": -3, "buggy": -3, "bug": -2, "bugs": -2, "crash": -3, "crashes": -3, "crashed": -3,
       "crashing": -3, "lag": -2, "laggy": -2.5, "glitch": -2, "glitches": -2, "glitchy": -2.5, "freeze": -2.5,
       "freezes": -2.5, "freezing": -2.5, "stutter": -2, "stuttering": -2, "unplayable": -3.5, "clunky": -2.5,
       "disappointing": -2.5, "disappointed": -2.5, "mediocre": -1.5, "poor": -2, "lackluster": -2,
       "sloppy": -2, "forgettable": -2, "repetitive": -2, "tedious": -2.5, "frustrating": -2.5, "unfair": -2,
       "shallow": -2, "generic": -1.5, "bland": -2, "ugly": -2.5, "outdated": -2, "overpriced": -3,
       "greedy": -2.5, "scam": -3.5, "waste": -3, "regret": -2.5, "hate": -3, "hated": -3, "unstable": -2.5,
       "slow": -1.5, "cluttered": -2, "confusing": -2, "unresponsive": -2.5, "muddy": -2, "flat": -1.5,
       "cringe": -2, "cringeworthy": -2.5, "predictable": -1.5, "lazy": -2, "rushed": -2, "unfinished": -2.5,
       "unoptimized": -3, "pay-to-win": -3, "microtransactions": -2, "desync": -2.5, "desyncs": -2.5,
       "wooden": -2, "stiff": -1.5, "grating": -2.5, "annoying": -2.5, "useless": -3, "pointless": -2.5,
       "disaster": -3.5, "trash": -3.5, "garbage": -3.5, "dead": -1.5, "toxic": -2.5, "cheaters": -2.5,
       "cheater": -2.5, "hackers": -2.5, "pop-in": -1.5}
LEXICON = {**POS, **NEG}
BOOST = {"very": 0.3, "really": 0.3, "extremely": 0.5, "incredibly": 0.5, "absolutely": 0.4, "so": 0.2,
         "totally": 0.3, "highly": 0.3, "super": 0.3}
DAMP = {"slightly": -0.3, "somewhat": -0.3, "kinda": -0.3, "fairly": -0.2, "bit": -0.3, "barely": -0.3}
NEGATE = {"not", "no", "never", "cannot", "without", "hardly", "neither", "nor", "isn't", "wasn't", "don't",
          "doesn't", "didn't", "can't", "couldn't", "won't", "wouldn't", "aren't", "weren't", "haven't",
          "hasn't", "hadn't", "n't", "isnt", "dont", "doesnt", "didnt", "cant", "lacks", "lack", "lacking"}
TOKEN_RE = re.compile(r"[a-z]+(?:['’-][a-z]+)*|[!?]")


class Scorer(Protocol):
    name: str

    def compound(self, text: str) -> float: ...


class LexiconScorer:
    name = "built-in heuristic lexicon (VADER not installed; unvalidated)"

    def compound(self, text: str) -> float:
        text = re.sub(r"\b(\w+)-free\b", r" flawless ", text.lower().replace("’", "'"))
        toks = TOKEN_RE.findall(text)
        total = 0.0
        for i, t in enumerate(toks):
            base = LEXICON.get(t)
            if base is None:
                continue
            val = base
            for back, w in enumerate(reversed(toks[max(0, i - 3):i])):
                if w in BOOST:
                    val += math.copysign(BOOST[w], val)
                elif w in DAMP:
                    val += math.copysign(DAMP[w], val)
                if w in NEGATE:
                    val *= -0.74
                    break
            total += val
        if "!" in toks and total:
            total += math.copysign(min(toks.count("!"), 3) * 0.3, total)
        return total / math.sqrt(total * total + 15) if total else 0.0


# Game-domain terms added to VADER's lexicon ONLY where VADER has no entry of its own (VADER values are never
# overridden). Values are on VADER's -4..+4 valence scale and were chosen by hand; they are a documented heuristic.
GAME_DOMAIN_TERMS = {
    "crash": -2.0, "crashes": -2.5, "crashed": -2.5, "crashing": -2.5, "buggy": -2.5, "bugged": -2.0,
    "bugs": -1.5, "bug": -1.0, "glitchy": -2.0, "glitches": -1.5, "glitch": -1.0, "laggy": -2.0, "lag": -1.5,
    "lags": -1.5, "lagging": -1.5, "stutter": -1.5, "stutters": -1.5, "stuttering": -1.8, "unplayable": -3.0,
    "unoptimized": -2.5, "unoptimised": -2.5, "desync": -2.0, "desyncs": -2.0, "softlock": -2.0, "freezes": -2.0,
    "freezing": -1.5, "clunky": -2.0, "grindy": -1.5, "overpriced": -2.5, "p2w": -2.5, "pay-to-win": -2.5,
    "cheaters": -2.0, "hackers": -2.0, "microtransactions": -1.5, "repetitive": -1.5, "tedious": -2.0,
    "janky": -2.0, "jank": -1.5, "optimized": 1.5, "optimised": 1.5, "addictive": 1.5, "replayable": 1.8,
    "polished": 2.0, "immersive": 2.0, "masterpiece": 3.2, "gorgeous": 3.0,
}


class VaderScorer:
    def __init__(self) -> None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        self._a = SentimentIntensityAnalyzer()
        added = {k: v for k, v in GAME_DOMAIN_TERMS.items() if k not in self._a.lexicon}
        self._a.lexicon.update(added)
        self.added_terms = sorted(added)
        try:
            from importlib.metadata import version
            ver = version("vaderSentiment")
        except Exception:  # noqa: BLE001  metadata missing in unusual installs
            ver = "?"
        self.name = f"VADER {ver} + {len(added)} game-domain terms"

    def compound(self, text: str) -> float:
        return float(self._a.polarity_scores(text)["compound"])


_SCORER: Scorer | None = None


def get_scorer(force_builtin: bool = False) -> Scorer:
    global _SCORER
    if force_builtin:
        return LexiconScorer()
    if _SCORER is None:
        try:
            _SCORER = VaderScorer()
        except ImportError:
            _SCORER = LexiconScorer()
    return _SCORER


def scorer_status() -> dict:
    """What engine is actually used - shown in the UI and stored with every analysis run."""
    s = get_scorer()
    return {"name": s.name, "is_vader": isinstance(s, VaderScorer),
            "note": ("vaderSentiment is installed and used." if isinstance(s, VaderScorer) else
                     "vaderSentiment is NOT installed: the built-in heuristic lexicon is used instead (not VADER).")}
