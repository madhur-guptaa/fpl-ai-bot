"""The question put to an LLM: the optimiser's options and "save", in shuffled order, answered with a letter."""
import hashlib
import json
import random
from dataclasses import dataclass
from datetime import date
from typing import Dict, List

from .news import anonymous
from .options import SAVE

LETTERS = "ABCDEFGHIJK"
POSITION_NAMES = {"GK": "Goalkeeper", "DEF": "Defender", "MID": "Midfielder", "FWD": "Forward"}
STATUS_NAMES = {"a": "available", "d": "doubtful", "i": "injured", "s": "suspended", "u": "unavailable", "n": "not eligible"}
SYSTEM = (
    "You are an expert Fantasy Premier League manager. You will see the transfer options a computer has found for "
    "a squad. Pick the one that will earn the squad the most points over the next three gameweeks. The projections "
    "are good but imperfect: judge them against each player's availability, news, minutes, form and fixtures.")
ASK_LETTER = "Answer with the letter of the best option and nothing else."
ASK_REASONING = ("Think briefly, in at most 80 words, about which projections are least trustworthy. Then finish with a "
                 "line of the form 'Answer: X', where X is the letter of the best option.")


@dataclass(frozen=True)
class Variant:
    news: str = "text"  # "text", "number" (status and chance only), "none", or "shuffled" between the players shown
    real_names: bool = False
    reasoning: bool = False


VARIANTS = {
    "news": Variant(),
    "no_news": Variant(news="none"),
    "number_only": Variant(news="number"),
    "shuffled_news": Variant(news="shuffled"),
    "real_names": Variant(real_names=True),
    "reasoning": Variant(reasoning=True),
}


@dataclass(frozen=True)
class Prompt:
    messages: List[dict]
    letters: Dict[str, int]  # letter -> option rank, or SAVE

    @property
    def fingerprint(self) -> str:
        """Changes when the question changes in any way, so an old answer is never matched to a new question."""
        return hashlib.sha256(json.dumps([self.messages, self.letters]).encode()).hexdigest()[:16]


def _availability(card: dict, variant: Variant) -> str:
    if variant.news == "none":
        return ""
    chance = "" if card["chance"] is None or card["status"] == "a" else f", {card['chance']:.0f}% chance of playing next"
    text = f"; status: {STATUS_NAMES.get(card['status'], 'unknown')}{chance}"
    news = card["news"] if variant.real_names else anonymous(card["news"])
    return text + (f'; news: "{news}"' if news and variant.news != "number" else "")


def _player(card: dict, label: str, clubs: Dict[int, str], variant: Variant) -> str:
    fixtures = ", ".join(f"GW{f['gw']} {clubs[f['opponent']]} ({'home' if f['home'] else 'away'}, difficulty {f['difficulty']})"
                         for f in card["fixtures"]) or "none"
    recent = "" if card["minutes_3"] is None else f", {card['minutes_3']} in the last 3 gameweeks"
    expected = "" if card["xg"] is None else f", xG {card['xg']}, xA {card['xa']}"
    return (f"{label} ({POSITION_NAMES[card['position']]}, {clubs[card['team']]}, £{card['price'] / 10:.1f}m)"
            f"{_availability(card, variant)}; form {card['form']}, {card['ppg']} points per game; "
            f"minutes: {card['minutes']:.0f} this season{recent}; "
            f"{card['goals']:.0f} goals, {card['assists']:.0f} assists{expected}; owned by {card['owned']}%; "
            f"fixtures: {fixtures}; projected {card['projected']:.1f} points")


def _shuffle_news(question: dict, rng: random.Random) -> List[dict]:
    """Every sold player keeps their own numbers but gets another sold player's status, chance and news."""
    donors = [o["out"] for o in question["options"]]
    order = donors[:]
    rng.shuffle(order)
    return [{**o, "out": {**o["out"], **{k: donor[k] for k in ("status", "chance", "news")}}}
            for o, donor in zip(question["options"], order)]


def build(question: dict, today: date, variant: Variant) -> Prompt:
    """The same question always gives the same order and codes, whatever the variant."""
    rng = random.Random(question["id"])
    cards = [c for o in question["options"] for c in (o["out"], o["in"])]
    club_ids = sorted({c["team"] for c in cards} | {f["opponent"] for c in cards for f in c["fixtures"]})
    numbers = rng.sample(range(1, len(club_ids) + 1), len(club_ids))
    clubs = {t: f"Club {n}" for t, n in zip(club_ids, numbers)}
    player_ids = sorted({c["id"] for c in cards})
    codes = dict(zip(player_ids, rng.sample(range(1, len(player_ids) + 1), len(player_ids))))
    names = {c["id"]: c["name"] if variant.real_names else f"Player {codes[c['id']]}" for c in cards}
    ranks = list(range(len(question["options"]))) + [SAVE]
    rng.shuffle(ranks)
    letters = dict(zip(LETTERS, ranks))
    shown = _shuffle_news(question, random.Random(question["id"] + "news")) if variant.news == "shuffled" else question["options"]

    lines = [f"Gameweek {question['gw']}. Today is {today.day} {today:%B}. The squad has one free transfer.", ""]
    for letter, rank in letters.items():
        if rank == SAVE:
            lines.append(f"{letter}. Make no transfer and save it for later.")
            continue
        o = shown[rank]
        lines += [f"{letter}. Projected gain for the starting eleven: {o['gain']:+.1f} points.",
                  f"   Sell {_player(o['out'], names[o['out']['id']], clubs, variant)}",
                  f"   Buy {_player(o['in'], names[o['in']['id']], clubs, variant)}"]
    lines += ["", ASK_REASONING if variant.reasoning else ASK_LETTER]
    return Prompt([{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}], letters)
