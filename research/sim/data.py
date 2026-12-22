"""
Season data as arrays. Players are referred to by a dense index within the season.

`Season` holds only what was public before each deadline. `Outcomes` holds the results and is a
separate object, so a function that is not given it cannot use the future.
"""
import sqlite3
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from research.dataset.build import DECISIONS_DB, RESULTS_DB

FIRST_GW = 2  # in gameweek 1 the season totals are last season's
FINAL_TEST_SEASONS = ("2025-26", "2026-27")
POSITIONS = ("GK", "DEF", "MID", "FWD")
UNKNOWN_PRICE = 10_000  # not in the game that week: nobody can afford it


@dataclass
class Week:
    gw: int
    table: pd.DataFrame  # one row per player in the season, NaN where not in the game yet
    fixtures: pd.DataFrame
    old_copy: bool
    price: np.ndarray
    team: np.ndarray
    available: np.ndarray  # status 'a': the app only buys these


@dataclass
class Season:
    name: str
    ids: np.ndarray  # dense index -> FPL player id
    names: List[str]
    position: List[str]
    weeks: Dict[int, Week] = field(default_factory=dict)

    @property
    def max_free_transfers(self) -> int:
        return 5 if self.name >= "2024-25" else 2

    def recent(self, gw: int, column: str, back: int) -> Optional[np.ndarray]:
        """
        How much a season total grew over the `back` gameweeks before `gw`. None when an out-of-date copy at
        either end would make it cover the wrong weeks.
        """
        now = pd.to_numeric(self.weeks[gw].table[column], errors="coerce").to_numpy(float)
        then = gw - back
        if self.weeks[gw].old_copy:
            return None
        if then < FIRST_GW:
            return now
        while then not in self.weeks:  # postponed in full (2022-23 GW7): the next copy has the same totals
            then += 1
        if self.weeks[then].old_copy:
            return None
        return now - pd.to_numeric(self.weeks[then].table[column], errors="coerce").fillna(0).to_numpy(float)


@dataclass
class Outcomes:
    points: Dict[int, np.ndarray]
    minutes: Dict[int, np.ndarray]


def _check_allowed(name: str, final_test: bool) -> None:
    if name in FINAL_TEST_SEASONS and not final_test:
        raise PermissionError(f"{name} is reserved for the final test (docs/decision-model-plan.md, phase 5)")


def load_season(name: str, final_test: bool = False) -> Season:
    _check_allowed(name, final_test)
    with sqlite3.connect(DECISIONS_DB) as db:
        players = pd.read_sql_query("SELECT * FROM players WHERE season=? ORDER BY gw, player_id", db, params=(name,))
        fixtures = pd.read_sql_query("SELECT * FROM fixtures WHERE season=?", db, params=(name,))
        old = dict(db.execute("SELECT gw, old_copy FROM weeks WHERE season=?", (name,)).fetchall())
    latest = players.drop_duplicates("player_id", keep="last").sort_values("player_id")
    ids = latest["player_id"].to_numpy()
    season = Season(name, ids, latest["name"].tolist(), latest["position"].tolist())
    for gw, rows in players.groupby("gw"):
        table = rows.set_index("player_id").reindex(ids)
        season.weeks[int(gw)] = Week(
            int(gw), table, fixtures[fixtures["gw"] == gw], bool(old[gw]),
            price=table["price"].fillna(UNKNOWN_PRICE).to_numpy(int),
            team=table["team_id"].fillna(-1).to_numpy(int),
            available=(table["status"] == "a").to_numpy())
    return season


def load_outcomes(season: Season, final_test: bool = False) -> Outcomes:
    _check_allowed(season.name, final_test)
    with sqlite3.connect(RESULTS_DB) as db:
        rows = pd.read_sql_query("SELECT player_id, gw, points, minutes FROM results WHERE season=?",
                                 db, params=(season.name,))

    def by_week(column: str) -> Dict[int, np.ndarray]:
        wide = rows.pivot(index="player_id", columns="gw", values=column).reindex(season.ids).fillna(0)
        return {int(gw): wide[gw].to_numpy(int) for gw in wide}

    return Outcomes(by_week("points"), by_week("minutes"))
