"""The eval checker must not flag correct answers (each case here was a real false positive)."""
from evals import checks


def test_decimal_pattern_handles_sentence_end_and_versions():
    pattern = checks.DECIMAL_PATTERN
    assert pattern.findall("Current Form: 6.6. Status") == ["6.6"]
    assert pattern.findall("xG 6.62, xA 2.28") == ["6.62", "2.28"]
    assert pattern.findall("v1.2.3 and 10.5") == ["10.5"]
    assert pattern.findall("£6.4m and 3.4%") == ["6.4", "3.4"]


def test_hyphenated_names_are_whole_words():
    names = {"Lewis", "Lewis-Potter", "Hill"}
    assert checks.names_in("Buy **Lewis-Potter**; Lewis-Potter's form", names) == {"Lewis-Potter"}
    assert checks.names_in("Lewis (DEF) and Hill.", names) == {"Lewis", "Hill"}


def test_team_full_names_satisfy_short_names():
    assert checks._mentions("vs. tottenham (home)", "Spurs")
    assert checks._mentions("against manchester united", "Man Utd")
    assert not checks._mentions("against manchester city", "Man Utd")
