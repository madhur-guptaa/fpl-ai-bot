"""
Gate 1: is the dataset complete, and does it ever show the future?

    uv run python -m research.dataset.audit

The key check compares each copy's season points with the results: a player's total before gameweek N
must equal the sum of gameweeks 1 to N-1. Lower means the copy is out of date; higher means it already
contains gameweek N. Gameweek 1 is different: until a season starts, FPL shows last season's totals (or
zeros), so there the check is that the totals are not a single gameweek's points.
"""
import sqlite3
from typing import Dict

import pandas as pd

from .build import DECISIONS_DB, RESULTS_DB

GATE_SEASONS = ("2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26")
GATE_USABLE = 0.95
MATCHING_PLAYERS = 0.98  # share of players whose totals must agree; FPL corrects a few scores later
MAX_ONE_GAMEWEEK = 50  # no player scores this many in a gameweek; last season's best had 200+
SCHEDULED = {"2022-23": 37}  # GW7 was postponed in full


def load() -> Dict[str, pd.DataFrame]:
    with sqlite3.connect(DECISIONS_DB) as db:
        tables = {t: pd.read_sql_query(f"SELECT * FROM {t}", db) for t in ("weeks", "players", "fixtures")}
    with sqlite3.connect(RESULTS_DB) as db:
        tables["results"] = pd.read_sql_query("SELECT * FROM results", db)
    return tables


def compare_totals(players: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Per gameweek: share of players whose season total matches, is behind, or is ahead of the results."""
    rows = []
    for (season, gw), copy in players.groupby(["season", "gw"]):
        before = results[(results["season"] == season) & (results["gw"] < gw)]
        expected = before.groupby("player_id")["points"].sum()
        diff = copy["total_points"].astype(float).values - copy["player_id"].map(expected).fillna(0).values
        played = copy["player_id"].isin(before.loc[before["minutes"] > 0, "player_id"]).values
        diff = diff[played] if played.any() else diff  # players who never played always match
        rows.append({"season": season, "gw": gw, "match": (diff == 0).mean(),
                     "behind": (diff < 0).mean(), "ahead": (diff > 0).mean()})
    return pd.DataFrame(rows)


def before_season(totals: pd.Series) -> bool:
    """Whether gameweek 1 totals are zeros or last season's, not points already scored in gameweek 1."""
    best = totals.astype(float).max()
    return best == 0 or best > MAX_ONE_GAMEWEEK


def audit(t: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per gameweek with everything the gate looks at."""
    weeks = t["weeks"].merge(compare_totals(t["players"], t["results"]), on=["season", "gw"])
    own_week = t["fixtures"][t["fixtures"]["event"] == t["fixtures"]["gw"]].groupby(["season", "gw"]).size()
    stats = t["players"].groupby(["season", "gw"]).agg(
        players=("player_id", "nunique"), duplicates=("player_id", lambda s: s.duplicated().sum()),
        no_price=("price", lambda s: s.isna().sum()), with_news=("news", lambda s: (s != "").sum()))
    weeks = weeks.join(own_week.rename("matches"), on=["season", "gw"]).join(stats, on=["season", "gw"])
    weeks["after_deadline"] = pd.to_datetime(weeks["copy_time"], utc=True) >= pd.to_datetime(weeks["deadline"], utc=True)
    weeks["has_results"] = [((t["results"]["season"] == s) & (t["results"]["gw"] == g)).any()
                            for s, g in zip(weeks["season"], weeks["gw"])]
    first = t["players"][t["players"]["gw"] == 1].groupby("season")["total_points"].apply(before_season)
    weeks["totals_ok"] = (weeks["match"] >= MATCHING_PLAYERS).where(weeks["gw"] > 1, weeks["season"].map(first))
    weeks["totals_ok"] = weeks["totals_ok"].astype(bool)
    weeks["usable"] = (~weeks["after_deadline"] & weeks["totals_ok"] & weeks["has_results"]
                       & (weeks["matches"].fillna(0) > 0) & (weeks["duplicates"] == 0) & (weeks["no_price"] == 0))
    return weeks


def main() -> None:
    weeks = audit(load())
    summary = weeks.groupby("season").agg(
        gameweeks=("gw", "size"), usable=("usable", "sum"), hours_before=("hours_before", "median"),
        old_copies=("old_copy", "sum"), after_deadline=("after_deadline", "sum"), players_with_news=("with_news", "median"))
    good = weeks[weeks["usable"] & (weeks["gw"] > 1)].groupby("season")
    summary = summary.join(good.agg(lowest_match=("match", "min"), most_ahead=("ahead", "max")))
    print(summary.round(3).to_string())
    bad = weeks[~weeks["usable"]]
    if len(bad):
        print("\nNot usable:")
        print(bad[["season", "gw", "hours_before", "match", "behind", "ahead", "matches", "has_results"]]
              .round(3).to_string(index=False))
    gate = weeks[weeks["season"].isin(GATE_SEASONS)]
    expected = sum(SCHEDULED.get(s, 38) for s in GATE_SEASONS)
    share = gate["usable"].sum() / expected
    print(f"\nGate 1: {gate['usable'].sum()}/{expected} usable ({share:.1%}), need {GATE_USABLE:.0%}: "
          f"{'PASS' if share >= GATE_USABLE else 'FAIL'}")


if __name__ == "__main__":
    main()
