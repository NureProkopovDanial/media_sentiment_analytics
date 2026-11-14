import pytest
from media_sentiment.preprocessing import (assess_text, clean_text, guess_language, normalised_key, EMPTY, NO_LETTERS, OK, TOO_SHORT)


@pytest.mark.parametrize("text,expected", [("", EMPTY), ("   ", EMPTY), (None, EMPTY), (float("nan"), EMPTY),
                                           ("!!! ???", NO_LETTERS), ("12345", NO_LETTERS), ("😀😀", NO_LETTERS),
                                           ("a", TOO_SHORT), ("Great game", OK)])
def test_assess_text(text, expected):
    assert assess_text(text) == expected


def test_negation_marking_stops_at_clause_boundary():
    out = clean_text("Not good, but graphics are great")
    assert "not_good" in out.split()
    assert "great" in out.split() and "not_great" not in out.split()


def test_contraction_negation():
    assert "not_fun" in clean_text("This isn't fun").split()
    assert "not_fun" in clean_text("This isn’t fun").split()


def test_unicode_letters_preserved():
    out = clean_text("Чудова гра! Świetna grafika 👍")
    assert "чудова" in out and "świetna" in out and "👍" in out


def test_urls_html_and_steam_markup_removed():
    out = clean_text("[h1]Great[/h1] <b>game</b> see https://x.com/a?b=1 &amp; more")
    assert "http" not in out and "<" not in out and "[h1]" not in out and "great" in out


def test_long_text_truncated():
    assert len(clean_text("good " * 10_000).split()) <= 1_100


def test_normalised_key_for_duplicates():
    assert normalised_key("Great GAME!!") == normalised_key("great game")


def test_language_guess():
    assert guess_language("This is a very good game and I love it") == "en"
    assert guess_language("Чудова гра, дуже сподобалась") == "cyrillic"
    assert guess_language("123") == "unknown"
