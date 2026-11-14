"""Transparent dictionary/rule-based aspect sentiment baseline (NOT a trained contextual ABSA model).

Pipeline: sentence split -> contrast-clause split (but/however/although...) -> sub-split on and/comma/semicolon
when both parts carry different aspects -> keyword matching with exclusion rules -> per-segment lexicon score.
Unmentioned aspects are reported as absent (never as neutral).

Keyword syntax (one list per aspect, so profiles stay plain ``dict[str, list[str]]``):
  ``word``        exact word or phrase (optional plural "s"; spaces in phrases also match hyphens)
  ``word*``       prefix match (``crash*`` -> crash, crashes, crashing)
  ``re:<regex>``  raw case-insensitive regular expression (author controls the boundaries)
  ``!<pattern>``  EXCLUSION: an include match that overlaps an exclusion match is discarded
                  (e.g. ``!sounds like`` stops "it sounds like fun" from counting as Audio).

Version history: ``GAME_ASPECTS_V1`` is the v3.0 dictionary, kept unchanged for the E2 comparison;
``GAME_ASPECTS`` (v2) fixes the false positives documented in docs/AUDIT_V3_1.md (mod* -> modern/model,
online -> purchases, look* -> "looking forward", worth/value -> generic praise, control*/menu*/sound* too broad).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from .lexicon import Scorer, get_scorer
from .preprocessing import normalise_unicode, strip_markup

# ----------------------------------------------------------------------------- v1 (v3.0) - kept for comparison only
GAME_ASPECTS_V1: dict[str, list[str]] = {
    "Graphics & Visuals": ["graphic*", "visual*", "animation*", "art style", "art direction", "texture*", "lighting",
                           "look*", "environment*", "scenery", "aesthetic*", "particle effect*", "cinematic*", "shader*"],
    "Gameplay & Mechanics": ["gameplay", "mechanic*", "combat", "gunplay", "puzzle*", "boss fight*", "progression",
                             "difficulty", "balance*", "level design", "game loop", "skill tree", "crafting"],
    "Story & Narrative": ["story*", "plot*", "narrative", "writing", "dialogue*", "character*", "ending*", "lore",
                          "quest*", "campaign", "world building"],
    "Technical Performance": ["performance", "fps", "frame rate", "framerate", "optimi*", "lag*", "stutter*",
                              "loading", "load time*", "resource usage", "gpu", "cpu", "ram", "memory leak"],
    "Bugs & Stability": ["bug*", "crash*", "glitch*", "freez*", "froze", "broken", "softlock*", "save corrupt*",
                         "unstable", "stability", "patch*", "hotfix*", "error*"],
    "Audio & Soundtrack": ["soundtrack*", "music", "audio", "sound*", "score", "voice act*", "voice cast", "sfx",
                           "voice over", "voiceover"],
    "Controls & UI": ["control*", "ui", "interface", "menu*", "hud", "camera", "keybind*", "inventory",
                      "controller", "keyboard", "ux"],
    "Multiplayer & Networking": ["multiplayer", "co-op", "coop", "matchmaking", "server*", "netcode", "desync*",
                                 "ping", "online", "cheater*", "hacker*", "pvp", "lobby", "lobbies"],
    "Content & Replayability": ["content", "replay*", "replayability", "dlc*", "expansion*", "variety", "length",
                                "hours of", "endgame", "end game", "mod*", "updates"],
    "Price & Monetization": ["price*", "pricing", "overpriced", "microtransaction*", "monetization", "pay to win",
                             "pay-to-win", "p2w", "worth", "value", "cost*", "paywall*", "loot box*", "lootbox*",
                             "money", "refund*", "greed*", "cash grab", "dollars"],
}

# ----------------------------------------------------------------------------- v2 (default)
_ADJ = (r"(?:great|good|amazing|beautiful|gorgeous|stunning|incredible|awesome|fantastic|nice|pretty|ugly|bad|"
        r"terrible|awful|horrible|dated|outdated|bland|realistic|gross|cheap|weird|janky|fine|decent|sharp|blurry)")
_RUN = r"(?:smooth(?:ly)?|well|great|fine|good|perfectly|flawless(?:ly)?|poorly|bad(?:ly)?|terribl[ey]|awful(?:ly)?|horribl[ey]|like (?:crap|garbage|trash|a dream|butter))"

GAME_ASPECTS: dict[str, list[str]] = {
    "Graphics & Visuals": [
        "graphic*", "visual*", "animation*", "animated", "art style", "artstyle", "art direction", "artwork",
        "texture*", "lighting", "shadows", "scenery", "aesthetic*", "particle effect*", "cinematic*", "shader*",
        "ray tracing", "raytracing", "pixel art", "character model*", "player model*", "color palette", "fidelity",
        "environments", "environment design",
        rf"re:\blooks?\s+(?:so\s+|really\s+|very\s+|absolutely\s+|quite\s+)?{_ADJ}\b",
        r"re:\b(?:good|great|nice|beautiful|best|ugly)[\s-]+looking\b",
        "!toxic environment*", "!community environment",
    ],
    "Gameplay & Mechanics": [
        "gameplay", "game play", "mechanic*", "combat", "gunplay", "shooting", "puzzle*", "boss fight*", "bosses",
        "progression", "difficulty", "balance", "balancing", "level design", "game loop", "gameplay loop",
        "core loop", "skill tree*", "crafting", "stealth", "exploration", "movement", "enemies", "enemy ai",
        "grind", "grinding", "grindy", "turn based", "abilities", "weapons", "build variety",
        "!trial and error",
    ],
    "Story & Narrative": [
        "story", "stories", "storyline*", "storytelling", "plot", "plots", "plotline*", "narrative*", "writing",
        r"re:\bwell[\s-]+written\b", "dialogue*", "dialog", "characters", "main character*", "character development",
        "ending", "endings", "lore", "quest*", "campaign", "world building", "worldbuilding", "companion*",
        "romance*", "cutscene*", "protagonist", "villain*",
        "!never ending", "!unending", "!character creat*", "!character customi*",
    ],
    "Technical Performance": [
        "performance", "fps", "frame rate*", "framerate*", "frames per second", "optimi*", "unoptimi*",
        "lag", "lags", "lagging", "laggy", "stutter*", "loading", "load time*", "loading screen*",
        "resource usage", "gpu", "cpu", "ram", "vram", "memory leak*", "steam deck", "dlss", "fsr",
        "resolution", "ultrawide", rf"re:\bruns?\s+{_RUN}", rf"re:\brunning\s+{_RUN}",
        "!voice performance*", "!acting performance*", r"!re:\bperformances?\s+of\s+the\s+(?:actor|actress|cast)",
    ],
    "Bugs & Stability": [
        "bug", "bugs", "buggy", "bugged", "crash*", "glitch*", "freeze", "freezes", "freezing", "froze",
        "broken", "softlock*", "save corrupt*", "corrupted save*", "unstable", "stability", "hotfix*",
        "error", "errors", "black screen", "unplayable",
        r"re:\b(?:won'?t|wont|doesn'?t|doesnt|does not|can'?t|cant|cannot|will not|would not|wouldn'?t)\s+"
        r"(?:even\s+)?(?:launch|start|load|open|boot)\b",
        "!trial and error", "!freezing cold",
    ],
    "Audio & Soundtrack": [
        "soundtrack*", "music", "musical", "audio", "sound", "sound design", "sound effect*", "sfx",
        "voice act*", "voice cast", "voice over", "voiceover", "voice line*", "voice performance*", "ost", "composer", "narrator",
        r"!re:\bsounds?\s+like\b", r"!re:\bsounds?\s+(?:fun|interesting|cool|great|good|amazing|awesome|nice|weird|silly|bad)\b",
        "!sound mind", "!safe and sound",
    ],
    "Controls & UI": [
        "controls", "control scheme", "controller", "controllers", "keybind*", "key bind*", "keyboard and mouse",
        "mouse and keyboard", "kbm", "ui", "user interface", "interface", "menu", "menus", "hud", "camera",
        "inventory", "ux", "input lag", "aim assist", "quality of life", "qol",
        "!camera work",
    ],
    "Multiplayer & Networking": [
        "multiplayer", "multi player", "co-op", "coop", "online play", "play online", "playing online",
        "online mode*", "online match*", "online multiplayer", "online server*", "matchmaking", "server",
        "servers", "netcode", "desync*", "ping", "high ping", "cheater*", "hacker*", "anti cheat", "anticheat",
        "pvp", "pve", "lobby", "lobbies", "teammate*", "team mate*", "ranked",
        "!discord server*",
    ],
    "Content & Replayability": [
        "content", "replay*", "dlc*", "expansion*", "variety", "length", "endgame", "end game",
        "mods", "modding", "modded", "mod support", "workshop", "updates", "new content",
        r"re:\bhours\s+of\s+(?:content|gameplay|fun|playtime)\b", r"re:\b(?:too|very|quite|really|pretty)\s+short\b",
        "!content creator*", r"!re:\blength\s+of\s+(?:the\s+)?loading",
    ],
    "Price & Monetization": [
        "price", "prices", "pricing", "priced", "overpriced", "underpriced", "full price", "price tag",
        "microtransaction*", "mtx", "monetization", "monetisation", "pay to win", "p2w", "battle pass*",
        "season pass*", "paywall*", "loot box*", "lootbox*", "cash grab", "refund*", "greed*", "dollars", "bucks",
        "money", "cost", "costs", "costly", "expensive", "on sale", "discount*", "free to play", "f2p",
        r"re:[$€£]\s?\d+", r"re:\b\d+(?:[.,]\d+)?\s?(?:usd|eur|euros?|dollars?|bucks)\b",
        r"re:\b(?:not\s+)?worth\s+(?:the\s+|your\s+|my\s+)?(?:money|price|cost|full price|asking price|\$|\d)",
        r"re:\bworth\s+(?:every|each)\s+(?:penny|cent|dollar)\b", r"re:\bvalue\s+for\s+(?:the\s+)?(?:money|price)\b",
        r"re:\b(?:good|great|bad|poor|terrible)\s+value\b",
        r"!re:\bin[\s-]+game\s+money\b", "!make money", "!earn money", "!money system",
    ],
}

MOVIE_ASPECTS: dict[str, list[str]] = {
    "Acting & Performances": ["acting", "actor*", "actress*", "cast", "performance*", "chemistry", "voice acting"],
    "Direction": ["director", "directing", "direction", "tone"],
    "Cinematography & Visuals": ["cinematograph*", "visual*", "effects", "special effects", "cgi", "shots",
                                 "camera work", "costume*", "set design"],
    "Plot & Narrative": ["plot*", "story*", "script", "screenplay", "narrative", "dialogue*", "ending*", "twist*",
                         "writing", "characters"],
    "Editing & Pacing": ["editing", "pace", "pacing", "runtime", "slow", "dragged"],
    "Soundtrack & Sound": ["soundtrack*", "music", "score", "sound", "audio", r"!re:\bsounds?\s+like\b"],
}
PROFILES = {"Video games": GAME_ASPECTS, "Movies / TV": MOVIE_ASPECTS}
DICTIONARY_VERSION = "game-aspects-v2"

CONTRAST_RE = re.compile(r"\b(?:but|however|although|though|yet|except|unfortunately|whereas|despite that)\b|\s[-–—]\s", re.I)
CONJ_RE = re.compile(r",|;|\band\b|&|\bwhile\b|\bas well as\b", re.I)
SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
POS_T, NEG_T = 0.05, -0.05


def _kw_regex(kw: str) -> str:
    if kw.startswith("re:"):
        return kw[3:]
    words = r"[\s-]+".join(re.escape(w) for w in kw.rstrip("*").split())
    if kw.endswith("*"):
        return r"\b" + words + r"\w*"
    return r"\b" + words + r"s?\b"


@dataclass(frozen=True)
class AspectMatcher:
    include: re.Pattern
    exclude: re.Pattern | None

    def find(self, text: str) -> list[str]:
        """Matched keyword strings in `text` that are not covered by an exclusion rule."""
        bad = [m.span() for m in self.exclude.finditer(text)] if self.exclude else []
        out = []
        for m in self.include.finditer(text):
            s, e = m.span()
            if any(s < be and bs < e for bs, be in bad):
                continue
            out.append(m.group(0))
        return out

    def search(self, text: str) -> bool:
        return bool(self.find(text))


@lru_cache(maxsize=64)
def _compile(profile_key: tuple) -> dict[str, AspectMatcher]:
    out = {}
    for aspect, kws in profile_key:
        # longer patterns first so the reported keyword is the most specific one ("sound design" before "sound")
        inc = [_kw_regex(k) for k in sorted((k for k in kws if not k.startswith("!")), key=len, reverse=True)]
        exc = [_kw_regex(k[1:]) for k in kws if k.startswith("!")]
        out[aspect] = AspectMatcher(re.compile("|".join(inc), re.I) if inc else re.compile(r"(?!x)x"),
                                    re.compile("|".join(exc), re.I) if exc else None)
    return out


def matchers_for(profile: dict[str, list[str]]) -> dict[str, AspectMatcher]:
    return _compile(tuple((a, tuple(k)) for a, k in profile.items()))


def detect_aspects(text: str, profile: dict[str, list[str]]) -> dict[str, list[str]]:
    """Aspect detection only (no sentiment): {aspect: [matched keywords]} for the whole text."""
    if not isinstance(text, str) or not text.strip():
        return {}
    t = normalise_unicode(strip_markup(text))
    res = {}
    for a, m in matchers_for(profile).items():
        hits = m.find(t)
        if hits:
            res[a] = hits
    return res


def make_profile(base: dict[str, list[str]], enabled: list[str] | None = None,
                 merge: dict[str, list[str]] | None = None, extra_keywords: dict[str, list[str]] | None = None
                 ) -> dict[str, list[str]]:
    """Return a configured profile. `merge` = {new_name: [existing aspects to merge]}."""
    prof = {k: list(v) for k, v in base.items() if enabled is None or k in enabled}
    for aspect, kws in (extra_keywords or {}).items():
        prof.setdefault(aspect, []).extend(kws)
    for new_name, members in (merge or {}).items():
        merged: list[str] = []
        for m in members:
            merged += prof.pop(m, [])
        if merged:
            prof[new_name] = merged
    return prof


def split_sentences(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    text = normalise_unicode(strip_markup(text))
    return [s.strip() for s in SENT_RE.split(text) if s and s.strip()]


def split_clauses(sentence: str) -> list[str]:
    return [c.strip(" ,;") for c in CONTRAST_RE.split(sentence) if c and c.strip(" ,;")]


def _label(comp: float) -> str:
    return "Positive" if comp >= POS_T else "Negative" if comp <= NEG_T else "Neutral"


@dataclass
class AspectMention:
    aspect: str
    label: str            # Positive / Negative / Neutral  (a mention exists, so Neutral is meaningful here)
    compound: float
    snippet: str          # the text segment that was scored (evidence)
    matched: str = ""     # keyword(s) that triggered the aspect


@dataclass
class AspectResult:
    mentions: list[AspectMention] = field(default_factory=list)

    def by_aspect(self) -> dict[str, dict]:
        """One verdict per aspect: mean compound over its mentions. `mixed` is True when the same review contains
        both a positive and a negative mention of the aspect."""
        out: dict[str, list[AspectMention]] = {}
        for m in self.mentions:
            out.setdefault(m.aspect, []).append(m)
        res = {}
        for a, ms in out.items():
            avg = sum(m.compound for m in ms) / len(ms)
            labels = {m.label for m in ms}
            res[a] = {"label": _label(avg), "compound": avg, "n_mentions": len(ms), "snippet": ms[0].snippet,
                      "matched": ", ".join(dict.fromkeys(m.matched for m in ms if m.matched)),
                      "mixed": {"Positive", "Negative"} <= labels,
                      "snippets": [m.snippet for m in ms]}
        return res


def _segments(clause: str, matchers: dict[str, AspectMatcher], scorer: Scorer) -> list[str]:
    """Split on conjunctions only where it separates different aspects; merge segments lacking sentiment."""
    parts = [p.strip() for p in CONJ_RE.split(clause) if p and p.strip()]
    if len(parts) < 2:
        return [clause]
    aspects_in = [{a for a, rx in matchers.items() if rx.search(p)} for p in parts]
    merged: list[str] = []
    cur, cur_aspects = parts[0], aspects_in[0]
    for p, asp in zip(parts[1:], aspects_in[1:]):
        # keep split only if both sides have a different aspect AND the current side carries sentiment itself
        if cur_aspects and asp and cur_aspects != asp and scorer.compound(cur) != 0.0:
            merged.append(cur)
            cur, cur_aspects = p, asp
        else:
            cur = f"{cur} {p}"
            cur_aspects = cur_aspects | asp
    merged.append(cur)
    return merged


def analyse_aspects(text: str, profile: dict[str, list[str]], scorer: Scorer | None = None) -> AspectResult:
    scorer = scorer or get_scorer()
    matchers = matchers_for(profile)
    result = AspectResult()
    for sent in split_sentences(text):
        for clause in split_clauses(sent):
            for seg in _segments(clause, matchers, scorer):
                hits = {a: rx.find(seg) for a, rx in matchers.items()}
                hits = {a: h for a, h in hits.items() if h}
                if not hits:
                    continue
                comp = scorer.compound(seg)
                for a, kws in hits.items():
                    result.mentions.append(AspectMention(a, _label(comp), comp, seg[:240],
                                                         ", ".join(dict.fromkeys(k.lower() for k in kws))))
    return result
