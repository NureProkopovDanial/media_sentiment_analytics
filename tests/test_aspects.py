from media_sentiment.aspects import GAME_ASPECTS, MOVIE_ASPECTS, analyse_aspects, make_profile, split_clauses
from media_sentiment.lexicon import LexiconScorer

S = LexiconScorer()


def res(text, prof=GAME_ASPECTS):
    return analyse_aspects(text, prof, S).by_aspect()


def test_word_boundaries_no_substring_false_positives():
    r = res("The sounds of the thunderstorm in my room were loud")   # 'ui' in 'quiet'-like substrings must not match UI
    assert "Controls & UI" not in res("It was a quiet and fluid evening")
    assert "Bugs & Stability" not in res("The debugging tools are great")   # 'debugging' != bug*  (prefix 'bug' not at word start)


def test_missing_aspect_is_not_reported_as_neutral():
    r = res("The graphics are stunning.")
    assert "Audio & Soundtrack" not in r and r["Graphics & Visuals"]["label"] == "Positive"


def test_multiple_aspects_one_sentence_get_different_sentiment():
    r = res("The graphics are amazing and the servers are terrible.")
    assert r["Graphics & Visuals"]["label"] == "Positive"
    assert r["Multiplayer & Networking"]["label"] == "Negative"


def test_contrast_clauses():
    r = res("The story is great but the performance is awful.")
    assert r["Story & Narrative"]["label"] == "Positive"
    assert r["Technical Performance"]["label"] == "Negative"


def test_negation_flips_bug_mention():
    assert res("No bugs, no crashes.")["Bugs & Stability"]["label"] == "Positive"
    assert res("Constant crashes ruin it.")["Bugs & Stability"]["label"] == "Negative"


def test_shared_adjective_across_two_aspects():
    r = res("The graphics and sound are amazing.")
    assert r["Graphics & Visuals"]["label"] == "Positive" and r["Audio & Soundtrack"]["label"] == "Positive"


def test_movie_profile_separate_from_game_profile():
    r = res("The acting was superb but the pacing dragged.", MOVIE_ASPECTS)
    assert "Acting & Performances" in r and "Multiplayer & Networking" not in r


def test_profile_enable_merge():
    p = make_profile(GAME_ASPECTS, enabled=["Technical Performance", "Bugs & Stability"],
                     merge={"Technical (merged)": ["Technical Performance", "Bugs & Stability"]})
    assert list(p) == ["Technical (merged)"]
    assert "Technical (merged)" in res("It crashes and lags", p)


def test_empty_input():
    assert res("") == {} and res(None) == {}


def test_clause_split():
    assert len(split_clauses("good but bad however fine")) == 3


# ----------------------------------------------------------------------------- v2 dictionary: false-positive regressions
import pytest  # noqa: E402

from media_sentiment.aspects import GAME_ASPECTS_V1, detect_aspects  # noqa: E402


@pytest.mark.parametrize("text,aspect", [
    ("A modern take on an old model of design", "Content & Replayability"),          # mod* -> modern/model
    ("I bought it online during the summer sale", "Multiplayer & Networking"),        # online purchase
    ("Looking forward to the sequel, look at the roadmap", "Graphics & Visuals"),    # look*
    ("It was worth the wait", "Price & Monetization"),                                # generic 'worth'
    ("The game has a lot of value as a sequel", "Price & Monetization"),             # generic 'value'
    ("You take control of a city and its people", "Controls & UI"),                   # control (verb/noun)
    ("It sounds like fun on paper", "Audio & Soundtrack"),                            # 'sounds like'
    ("A never-ending stream of content creators", "Story & Narrative"),               # never-ending
    ("Learning through trial and error", "Bugs & Stability"),                         # 'error'
    ("The costumes are cute", "Price & Monetization"),                                # cost* -> costume
    ("In-game money is easy to earn", "Price & Monetization"),                        # in-game currency
    ("I joined their Discord server", "Multiplayer & Networking"),
])
def test_v2_false_positives_removed(text, aspect):
    assert aspect not in detect_aspects(text, GAME_ASPECTS)


@pytest.mark.parametrize("text,aspect", [
    ("A modern take on an old model of design", "Content & Replayability"),
    ("I bought it online during the summer sale", "Multiplayer & Networking"),
    ("Looking forward to the sequel", "Graphics & Visuals"),
])
def test_v1_had_these_false_positives(text, aspect):
    """Documents the v1 behaviour that motivated v2 (used in the E2 comparison)."""
    assert aspect in detect_aspects(text, GAME_ASPECTS_V1)


@pytest.mark.parametrize("text,aspect", [
    ("Mods and the Steam workshop keep it alive", "Content & Replayability"),
    ("Online play is laggy", "Multiplayer & Networking"),
    ("The game looks gorgeous", "Graphics & Visuals"),
    ("Not worth the full price", "Price & Monetization"),
    ("Worth every penny", "Price & Monetization"),
    ("Great value for money", "Price & Monetization"),
    ("$60 for this?", "Price & Monetization"),
    ("The controls are clunky", "Controls & UI"),
    ("The sound design is incredible", "Audio & Soundtrack"),
    ("The voice performance was great", "Audio & Soundtrack"),
    ("It won't even launch", "Bugs & Stability"),
    ("Runs smoothly on the Steam Deck", "Technical Performance"),
    ("Too short for the price", "Content & Replayability"),
])
def test_v2_true_positives(text, aspect):
    assert aspect in detect_aspects(text, GAME_ASPECTS)


def test_story_positive_crash_negative_example_from_spec():
    r = res("The story is excellent, but the game crashes constantly.")
    assert r["Story & Narrative"]["label"] == "Positive"
    assert r["Bugs & Stability"]["label"] == "Negative"
    assert r["Bugs & Stability"]["matched"] == "crashes"


def test_mixed_flag_within_one_review():
    r = res("The combat is great. Later the combat becomes terrible.")
    assert r["Gameplay & Mechanics"]["mixed"] is True


def test_negated_sentiment_on_aspect():
    assert res("The graphics are not good.")["Graphics & Visuals"]["label"] == "Negative"


def test_evidence_snippet_and_keyword_reported():
    r = res("Honestly the soundtrack is amazing.")
    assert "soundtrack" in r["Audio & Soundtrack"]["snippet"] and r["Audio & Soundtrack"]["matched"] == "soundtrack"


def test_vader_engine_name_is_honest():
    from media_sentiment.lexicon import scorer_status
    st = scorer_status()
    if st["is_vader"]:
        assert st["name"].startswith("VADER")
    else:
        assert "VADER" not in st["name"].split("(")[0] and "не встановлено" in st["name"].lower()


def test_vader_domain_terms_when_installed():
    pytest.importorskip("vaderSentiment")
    from media_sentiment.lexicon import VaderScorer
    v = VaderScorer()
    assert v.compound("the game crashes constantly") < -0.05
    assert v.compound("the story is excellent") > 0.05
