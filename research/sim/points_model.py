"""
B3: a gradient-boosted model of the points a player scores in one gameweek, 0 to 2 weeks ahead.

Features come only from pre-deadline copies; recent form is the change between copies, not the results.
"""
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import Outcomes, Season
from .projections import HORIZON

FIRST_GW = 2  # in gameweek 1 the season totals are last season's
TOTALS = ("total_points", "minutes", "goals", "assists", "clean_sheets", "xg", "xa")
RECENT = (1, 3, 5)  # gameweeks back
STATUS_CODE = {"a": 0, "d": 1, "i": 2, "s": 3, "n": 4, "u": 5}
POSITION_CODE = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}


def _team_rates(season: Season, gw: int) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Goals and clean sheets per gameweek so far, by team."""
    table, played = season.weeks[gw].table, max(gw - 1, 1)
    grouped = table.groupby("team_id")
    return (grouped["goals"].sum() / played).to_dict(), (grouped["clean_sheets"].max() / played).to_dict()


def player_features(season: Season, gw: int) -> pd.DataFrame:
    t = season.weeks[gw].table
    f = pd.DataFrame(index=t.index)
    for column in ("form", "ppg", "ep_next", "price", "selected_pct", "chance_next", "penalties_order"):
        f[column] = pd.to_numeric(t[column], errors="coerce").astype(float)
    f["chance_next"] = f["chance_next"].fillna(100)  # FPL leaves it empty when there is no doubt
    f["net_transfers"] = (t["transfers_in"] - t["transfers_out"]).astype(float)
    f["status"] = t["status"].map(STATUS_CODE).astype(float)
    f["position"] = [POSITION_CODE[p] for p in season.position]
    f["gw"] = gw
    for column in TOTALS:
        now = pd.to_numeric(t[column], errors="coerce").astype(float)
        f[f"{column}_per_gw"] = now / max(gw - 1, 1)
        for back in RECENT:
            then = gw - back
            earlier = season.weeks[then].table[column].astype(float).fillna(0) if then >= FIRST_GW and then in season.weeks else 0.0
            f[f"{column}_last{back}"] = now - earlier
    return f


def fixture_features(season: Season, gw: int, target: int) -> pd.DataFrame:
    """The player's team's fixtures in gameweek `target`, as scheduled before the deadline of `gw`."""
    week = season.weeks[gw]
    goals, clean = _team_rates(season, gw)
    rows: List[dict] = []
    for fx in week.fixtures[week.fixtures["event"] == target].itertuples():
        for team, opponent, difficulty, home in ((fx.home_id, fx.away_id, fx.home_difficulty, 1),
                                                 (fx.away_id, fx.home_id, fx.away_difficulty, 0)):
            rows.append({"team": team, "matches": 1, "home": home, "difficulty": difficulty,
                         "opp_goals": goals.get(opponent, np.nan), "opp_clean": clean.get(opponent, np.nan)})
    columns = ["matches", "home", "difficulty", "opp_goals", "opp_clean"]
    if not rows:
        return pd.DataFrame(0.0, index=week.table.index, columns=columns + ["team_goals", "team_clean", "ahead"])
    per_team = pd.DataFrame(rows).groupby("team").agg(matches=("matches", "sum"), home=("home", "mean"),
                                                      difficulty=("difficulty", "mean"), opp_goals=("opp_goals", "mean"),
                                                      opp_clean=("opp_clean", "mean"))
    out = per_team.reindex(week.team).set_axis(week.table.index)
    out["matches"] = out["matches"].fillna(0)
    out["team_goals"] = [goals.get(t, np.nan) for t in week.team]
    out["team_clean"] = [clean.get(t, np.nan) for t in week.team]
    out["ahead"] = target - gw
    return out


def features(season: Season, gw: int, target: int, players: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    players = player_features(season, gw) if players is None else players
    return pd.concat([players, fixture_features(season, gw, target)], axis=1)


def train(seasons: Iterable[Tuple[Season, Outcomes]]) -> HistGradientBoostingRegressor:
    xs, ys = [], []
    for season, outcomes in seasons:
        for gw, week in season.weeks.items():
            if gw < FIRST_GW or week.old_copy:
                continue
            players = player_features(season, gw)
            for target in range(gw, gw + HORIZON):
                if target not in outcomes.points:
                    continue
                x = features(season, gw, target, players)
                keep = ((x["matches"] > 0) & (x["status"] < STATUS_CODE["u"])).to_numpy()
                xs.append(x[keep])
                ys.append(outcomes.points[target][keep])
    model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.04, max_leaf_nodes=24, min_samples_leaf=200,
                                          l2_regularization=5.0, random_state=0)
    return model.fit(pd.concat(xs), np.concatenate(ys))


def project(model: HistGradientBoostingRegressor, season: Season) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """(next gameweek, next HORIZON gameweeks) projections for every gameweek, rounded like the app's."""
    nearest, total = {}, {}
    for gw in season.weeks:
        if gw < FIRST_GW:
            continue
        players, weekly = player_features(season, gw), []
        for target in range(gw, gw + HORIZON):
            x = features(season, gw, target, players)
            active = ((x["matches"] > 0) & (x["status"] < STATUS_CODE["u"])).to_numpy()
            weekly.append(np.where(active, model.predict(x), 0.0))
        nearest[gw], total[gw] = weekly[0].round(1), np.sum(weekly, axis=0).round(1)
    return nearest, total
