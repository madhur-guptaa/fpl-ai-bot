"""Shared fixtures: a small synthetic squad and player pool (no database, no network)."""
import pandas as pd
import pytest

# (player_id, position, team_id): 2 GK, 5 DEF, 5 MID, 3 FWD, each from a different club
SQUAD_ROWS = ([(1, "GK", 10), (2, "GK", 11)] + [(10 + i, "DEF", 20 + i) for i in range(5)]
              + [(20 + i, "MID", 30 + i) for i in range(5)] + [(30 + i, "FWD", 40 + i) for i in range(3)])
SQUAD_POINTS = {1: 10, 2: 1, 10: 9, 11: 8, 12: 7, 13: 2, 14: 1, 20: 12, 21: 11, 22: 10, 23: 3, 24: 2,
                30: 9, 31: 8, 32: 0}


@pytest.fixture
def squad():
    return pd.DataFrame([{"player_id": p, "name": f"P{p}", "team_id": t, "position": pos, "selling_price": 50}
                         for p, pos, t in SQUAD_ROWS])


@pytest.fixture
def players():
    """The squad plus outside options, all priced £5.0m unless noted."""
    rows = [(p, f"P{p}", t, pos, 5.0, "a") for p, pos, t in SQUAD_ROWS] + [
        (100, "BenchGK", 90, "GK", 5.0, "a"),
        (101, "BigDef", 91, "DEF", 5.0, "a"),
        (102, "BigFwd", 92, "FWD", 5.0, "a"),
        (103, "InjFwd", 93, "FWD", 5.0, "i"),
        (104, "PricyMid", 94, "MID", 9.0, "a"),
    ]
    return pd.DataFrame(rows, columns=["player_id", "name", "team_id", "position", "price", "status"])


@pytest.fixture
def projections():
    return pd.Series({**SQUAD_POINTS, 100: 10.5, 101: 15, 102: 14, 103: 50, 104: 40}, dtype=float)


@pytest.fixture
def team_names():
    return {i: f"Club{i}" for i in range(100)}
