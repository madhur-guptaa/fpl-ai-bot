"""Projected points per player and gameweek, from pre-deadline data only."""
from typing import Dict

import numpy as np
import pandas as pd

from fpl_bot import optimizer

from .data import Season, Week

HORIZON = optimizer.DEFAULT_HORIZON


def _app_tables(week: Week):
    players = week.table.reset_index().rename(columns={"ppg": "points_per_game"})
    players["status"] = players["status"].fillna("u")
    players["team_id"] = players["team_id"].fillna(-1).astype(int)
    fixtures = week.fixtures.rename(columns={"event": "gameweek", "home_id": "home_team_id", "away_id": "away_team_id"}
                                    ).drop(columns="gw")
    return players, fixtures


def app(week: Week, horizon: int = HORIZON) -> np.ndarray:
    """The app's own projection."""
    players, fixtures = _app_tables(week)
    return optimizer.project_points(players, fixtures, week.gw, horizon).to_numpy(float)


def fpl_expected(week: Week, horizon: int = HORIZON) -> np.ndarray:
    """FPL's expected points for the next gameweek, scaled by fixture difficulty for later ones."""
    players, fixtures = _app_tables(week)
    expected = pd.to_numeric(players["ep_next"], errors="coerce").fillna(0.0)
    total = expected.copy()
    for gw in range(week.gw + 1, week.gw + horizon):
        multipliers = optimizer._team_fixture_multipliers(fixtures, gw)
        total += expected * players["team_id"].map(multipliers).fillna(0.0)
    return total.round(1).to_numpy(float)


def for_season(season: Season, method, horizon: int) -> Dict[int, np.ndarray]:
    return {gw: method(week, horizon) for gw, week in season.weeks.items()}
