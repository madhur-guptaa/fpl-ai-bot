import pytest

from fpl_bot.assistant import classify_intent, wants_advice


@pytest.mark.parametrize("question, intent", [
    ("Should I captain Bruno this week?", "player_advice"),       # 'run' inside 'Bruno' is not a fixture word
    ("Help me with transfers this week.", "player_advice"),
    ("Which teams have the easiest fixtures over the next three gameweeks?", "fixture_analysis"),
    ("Who has a good run of games?", "fixture_analysis"),
    ("Tell me about Arsenal's history.", "general"),
    ("Who has the highest xG this season?", "general"),           # generic 'who' is not a plan request
    ("Is Saka fit to start?", "general"),
    ("Who does Saka play next, and is it a hard game?", "general"),
    ("What's the best option under £6m?", "general"),
    ("Who should I start this week?", "player_advice"),
    ("Which of my players should I sell?", "player_advice"),
    ("Who should I captain this week?", "player_advice"),
    ("Should I get Salah in?", "player_advice"),
    ("Bring in a midfielder for Rice?", "player_advice"),
    ("Rate my team.", "player_advice"),
])
def test_classify_intent(question, intent):
    assert classify_intent(question) == intent


def test_advice_detected_even_when_routed_to_fixtures():
    question = "Who should I bring in for a good fixture run?"
    assert classify_intent(question) == "fixture_analysis"
    assert wants_advice(question)


def test_fixture_is_not_the_advice_word_fix():
    assert not wants_advice("Show the fixture list for Arsenal.")
