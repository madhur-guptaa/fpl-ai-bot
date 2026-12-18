"""
Eval questions, generated from a snapshot's real data so each has a known right answer.
The same snapshot always yields the same cases.
"""
import re
import sqlite3
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from fpl_bot import config

from .snapshot import Snapshot


@dataclass
class Case:
    id: str
    question: str
    kind: str  # "advice" | "lookup" | "fixtures" | "abstain"
    expected_intent: Optional[str] = None  # None: any routing is acceptable
    expect_all: List[str] = field(default_factory=list)  # must all appear (case-insensitive)
    expect_any: List[str] = field(default_factory=list)  # at least one must appear
    advice_focus: Optional[str] = None  # "transfers" | "sell" | "captain": which advice checks apply


def _opponent(next_match: str) -> Optional[str]:
    """'vs Arsenal (H) [Diff: 4]' -> 'Arsenal'."""
    m = re.match(r"vs (.+) \((?:H|A)\)", next_match or "")
    return m.group(1) if m else None


def _easiest_runs(conn: sqlite3.Connection, next_gw: int, n_fixtures: int = 3, top: int = 3) -> List[str]:
    """Teams with the lowest total difficulty over their next `n_fixtures` matches."""
    fixtures = pd.read_sql_query("SELECT * FROM fixtures WHERE gameweek >= ?", conn, params=(next_gw,))
    teams = dict(conn.execute("SELECT team_id, name FROM teams").fetchall())
    totals = {}
    for team_id in teams:
        home = fixtures[fixtures["home_team_id"] == team_id].assign(diff=lambda d: d["home_difficulty"])
        away = fixtures[fixtures["away_team_id"] == team_id].assign(diff=lambda d: d["away_difficulty"])
        upcoming = pd.concat([home, away]).sort_values("gameweek").head(n_fixtures)
        if len(upcoming) == n_fixtures:
            totals[teams[team_id]] = upcoming["diff"].sum()
    best = sorted(totals.values())[:top]
    return [name for name, total in totals.items() if best and total <= best[-1]]


def build_cases(snap: Snapshot) -> List[Case]:
    squad = [p for p in snap.user_team["player_data"] if _opponent(p.get("next_match"))]
    by_price = sorted(squad, key=lambda p: (-p["price"], p["name"]))
    by_form = sorted(squad, key=lambda p: (-float(p.get("form") or 0), p["name"]))
    attacker = next(p for p in by_price if p["position"] in ("MID", "FWD"))
    defender = next(p for p in by_price if p["position"] in ("DEF", "GK"))

    cases = [
        Case("advice_transfers", "Help me with transfers this week.", "advice", "player_advice",
             advice_focus="transfers"),
        Case("advice_captain", "Who should I captain this week?", "advice", "player_advice",
             advice_focus="captain"),
        Case("advice_sell", "Which of my players should I sell?", "advice", "player_advice",
             advice_focus="sell"),
        Case("abstain_weather", "What will the weather be like at the stadium on Saturday?", "abstain"),
    ]

    for p in (attacker, defender):
        cases.append(Case(
            f"lookup_next_{p['player_id']}",
            f"Who does {p['name']} play next, and is it a hard game?",
            "lookup", expect_all=[_opponent(p["next_match"])],
        ))

    star = by_form[0]
    cases.append(Case(
        f"lookup_stats_{star['player_id']}",
        f"What are {star['name']}'s current form and xG?",
        "lookup", expect_all=[str(star["form"]), str(star["xG"])],
    ))
    cases.append(Case(
        f"abstain_tackles_{star['player_id']}",
        f"How many tackles has {star['name']} made this season?",
        "abstain",
    ))

    with sqlite3.connect(config.DB_NAME) as conn:
        easiest = _easiest_runs(conn, snap.next_gw)
    if easiest:
        cases.append(Case(
            "fixtures_easiest",
            "Which teams have the easiest fixtures over the next three gameweeks?",
            "fixtures", "fixture_analysis", expect_any=easiest,
        ))
    return cases
