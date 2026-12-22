"""Prompts, news parsing and answer reading for the LLM chooser. No model or dataset needed."""
import math
from datetime import date

import pytest

from research.llm import client, news, prompt
from research.llm.prompt import SAVE, VARIANTS


def card(i, name, text="", status="a", chance=None):
    return {"id": i, "name": name, "position": "MID", "team": i % 7 + 1, "price": 65, "status": status, "chance": chance, "news": text,
            "form": 4.0, "ppg": 4.1, "minutes": 900, "minutes_3": 270, "goals": 3, "assists": 2, "xg": None, "xa": None, "owned": 5.0,
            "fixtures": [{"gw": 17, "home": True, "opponent": 9, "difficulty": 2}], "next": 4.0, "projected": 12.5}


QUESTION = {"id": "2023-24_17_random_0", "season": "2023-24", "gw": 17, "options": [
    {"out": card(1, "Salah", "Hamstring injury - Expected back 04 Jan", "i", 0), "in": card(2, "Palmer"), "gain": 5.0, "bank_after": 3},
    {"out": card(3, "Mitrović", "Transferred to Al Hilal", "u", 0), "in": card(4, "Haaland"), "gain": 3.0, "bank_after": 0},
    {"out": card(5, "Saka"), "in": card(6, "Foden"), "gain": 0.5, "bank_after": 1}]}


def text(variant):
    return prompt.build(QUESTION, date(2023, 12, 15), VARIANTS[variant]).messages[1]["content"]


@pytest.mark.parametrize("given, today, days", [
    ("Knee injury - Expected back 04 Jan", date(2023, 12, 15), 20), ("Suspended until 21 Dec", date(2023, 12, 15), 6),
    ("Knock - Expected back 10 Dec", date(2023, 12, 15), 0), ("Knock - Unknown return date", date(2023, 12, 15), None),
    ("Knock - Expected back 31 Feb", date(2023, 12, 15), None), ("", date(2023, 12, 15), None)])
def test_days_until_back(given, today, days):
    assert news.days_until_back(given, today) == days


def test_names_and_new_clubs_are_hidden_unless_asked_for():
    hidden = text("news")
    assert not any(n in hidden for n in ("Salah", "Palmer", "Mitrović", "Haaland", "Saka", "Foden", "Al Hilal", "2023"))
    assert "Expected back 04 Jan" in hidden and "Has left for another club" in hidden
    assert "Salah" in text("real_names") and "Al Hilal" in text("real_names")


def test_each_variant_shows_only_its_news():
    assert "status" not in text("no_news") and "Hamstring" not in text("no_news")
    assert "0% chance" in text("number_only") and "Hamstring" not in text("number_only")
    assert text("shuffled_news").count("news:") == text("news").count("news:") and text("shuffled_news") != text("news")


def test_every_variant_uses_the_same_order_and_covers_every_option():
    built = [prompt.build(QUESTION, date(2023, 12, 15), v).letters for v in VARIANTS.values()]
    assert all(b == built[0] for b in built) and sorted(built[0].values()) == [SAVE, 0, 1, 2]


@pytest.mark.parametrize("answer, reasoning, letter", [
    ("C", False, "C"), ("**B.** because", False, "B"), ("Option D", False, "D"), ("Z", False, None), ("", False, None),
    ("Player A looks doubtful.\nAnswer: C", True, "C"), ("**Answer: B**", True, "B"), ("I like A", True, None)])
def test_read_letter(answer, reasoning, letter):
    assert client.read_letter(answer, "ABCD", reasoning) == letter


def test_letter_probabilities_ignore_other_tokens_and_sum_to_one():
    top = [{"token": "A", "logprob": math.log(0.6)}, {"token": " B", "logprob": math.log(0.2)}, {"token": "The", "logprob": math.log(0.2)}]
    assert client.letter_probabilities(top, "ABC") == pytest.approx({"A": 0.75, "B": 0.25, "C": 0.0})


def test_client_reads_settings_and_the_reply(monkeypatch):
    for key, value in {"LLM_BASE_URL": "http://x/v1/", "LLM_MODEL": "m", "LLM_API_KEY": "k", "LLM_EXTRA_BODY": '{"seed": 1}'}.items():
        monkeypatch.setenv(key, value)
    sent = {}
    monkeypatch.setattr(client.ChatClient, "_post", lambda self, body: sent.update(body) or {
        "choices": [{"message": {"content": "B"}, "logprobs": {"content": [{"top_logprobs": [{"token": "B", "logprob": 0.0}]}]}}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 1}})
    c = client.ChatClient()
    reply = c.choose([], "ABC", False)
    assert c.url == "http://x/v1/chat/completions" and sent["seed"] == 1 and reply.choice == "B" and reply.probabilities["B"] == 1
