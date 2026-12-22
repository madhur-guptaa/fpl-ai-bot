"""Simulator rules, and the fast planner against the app's own planner on random players. No dataset needed."""
import numpy as np
import pandas as pd
import pytest

from fpl_bot import optimizer
from research.experiments import baselines
from research.sim import data, engine, points_model, squads
from research.sim.engine import Lineup, Move, Squad

POS = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3


def make_season(seed, n=160):
    rng = np.random.default_rng(seed)
    position = [("GK", "DEF", "MID", "FWD")[i % 4] for i in range(n)]
    table = pd.DataFrame({"player_id": range(n), "status": rng.choice(list("aaaaadis"), n), "team_id": rng.integers(1, 21, n),
                          "selected_pct": rng.uniform(0, 30, n), "price": rng.integers(40, 95, n)}).set_index("player_id")
    week = data.Week(5, table, pd.DataFrame(), False, table["price"].to_numpy(int), table["team_id"].to_numpy(int),
                     (table["status"] == "a").to_numpy())
    season = data.Season("2023-24", np.arange(n), [f"P{i}" for i in range(n)], position, {5: week})
    return season, week, np.round(rng.uniform(0, 20, n), 1)


@pytest.mark.parametrize("seed", range(6))
def test_fast_planner_matches_the_app(seed):
    season, week, projected = make_season(seed)
    pool = pd.DataFrame({"player_id": season.ids, "name": season.names, "team_id": week.team, "position": season.position,
                         "price": week.price / 10, "status": week.table["status"].values})
    proj = pd.Series(projected, index=season.ids)
    for squad in squads.random_squads(season, 5, 3, np.random.default_rng(seed)):
        squad = Squad(squad.players, tuple(p - 4 for p in squad.paid), squad.bank, 2)
        frame = pool.set_index("player_id").loc[list(squad.players)].reset_index()
        frame["selling_price"] = [optimizer.selling_price_tenths(a, int(week.price[p])) for p, a in zip(squad.players, squad.paid)]
        assert engine.pick_lineup(squad.players, season.position, projected).starters
        ours = engine.rank_moves(squad, season, week, projected)
        app = optimizer.rank_transfers(frame, pool, proj, squad.bank, {})
        assert {(m.out, m.gain, m.bank_after) for m in ours if m.gain} == {(s.out_id, s.gain, s.bank_after) for s in app}
        moves, after = engine.plan(squad, season, week, projected)
        app_moves, _ = optimizer.plan_transfers(frame, pool, proj, squad.bank, {}, 2)
        assert [(m.out, m.into) for m in moves] == [(s.out_id, s.in_id) for s in app_moves]
        assert len(after.players) == 15 and after.free_transfers == 2 - len(moves)


def test_lineup_matches_the_apps_best_xi():
    season, week, projected = make_season(9)
    for squad in squads.random_squads(season, 5, 10, np.random.default_rng(1)):
        lineup = engine.pick_lineup(squad.players, season.position, projected)
        frame = pd.DataFrame({"player_id": squad.players, "position": [season.position[p] for p in squad.players]})
        assert round(sum(projected[lineup.starters]), 1) == optimizer.best_xi_points(frame, pd.Series(projected))
        assert len(lineup.starters) == 11 and len(lineup.bench) == 4 and season.position[lineup.bench[0]] == "GK"


def score(absent, captain=7, vice=12, starters=(0, 2, 3, 4, 7, 8, 9, 10, 12, 13, 14), bench=(1, 5, 11, 6)):
    points, minutes = np.arange(1, 16), np.full(15, 90)
    minutes[list(absent)] = 0
    return engine.score_lineup(Lineup(list(starters), list(bench), captain, vice), POS, np.where(minutes > 0, points, 0), minutes)


def test_scoring_captain_and_substitutions():
    full = sum(p + 1 for p in (0, 2, 3, 4, 7, 8, 9, 10, 12, 13, 14))
    assert score([]) == full + 8
    assert score([7]) == full - 8 + 6 + 13               # vice doubled, first outfield sub (player 5) comes in
    assert score([0]) == full - 1 + 2 + 8                 # keeper only for keeper
    assert score([2, 5]) == full - 3 + 7 + 8              # a third defender is needed, so player 11 is passed over
    assert score([7, 12]) == full - 8 - 13 + 6 + 12       # neither captain nor vice played


def test_transfer_keeps_half_the_profit_and_uses_a_free_transfer():
    season, week, _ = make_season(0)
    squad = Squad(tuple(range(15)), (50,) * 15, 10, 2)
    after = engine.apply_move(squad, Move(3, 100, 5.0, 7), week)
    assert after.players[3] == 100 and after.paid[3] == week.price[100] and after.bank == 7 and after.free_transfers == 1


def test_free_transfer_cap_by_season():
    old, _, _ = make_season(0)
    new = data.Season("2024-25", old.ids, old.names, old.position)
    squad = Squad((), (), 0, 2)
    assert engine.next_gameweek(squad, old).free_transfers == 2 and engine.next_gameweek(squad, new).free_transfers == 3


def test_random_squads_are_legal():
    season, week, _ = make_season(3)
    for squad in squads.random_squads(season, 5, 20, np.random.default_rng(0)):
        assert [season.position[p] for p in squad.players] == POS and len(set(squad.players)) == 15
        assert np.bincount(week.team[list(squad.players)]).max() <= 3


def test_final_test_seasons_are_locked():
    with pytest.raises(PermissionError):
        data.load_season("2025-26")


def test_model_features_ignore_later_gameweeks():
    """Features for gameweek 5 must not change when every later copy is altered."""
    season, week, _ = make_season(4)
    rng = np.random.default_rng(0)
    columns = ["form", "ppg", "ep_next", "chance_next", "penalties_order", "transfers_in", "transfers_out", "total_points",
               "minutes", "goals", "assists", "clean_sheets", "xg", "xa"]
    fixtures = pd.DataFrame({"event": [5, 6], "home_id": [1, 3], "away_id": [2, 1], "home_difficulty": [2, 3], "away_difficulty": [4, 3]})
    for gw in range(1, 8):
        table = week.table.assign(**{c: rng.uniform(0, 9, len(week.table)) for c in columns})
        season.weeks[gw] = data.Week(gw, table, fixtures, False, week.price, week.team, week.available)
    before = points_model.features(season, 5, 6)
    for gw in (6, 7):
        season.weeks[gw].table[columns] = -999.0
    pd.testing.assert_frame_equal(before, points_model.features(season, 5, 6))
    assert before["matches"].max() == 1 and (before["ahead"].dropna() == 1).all()


def test_interval_covers_the_mean():
    index = pd.MultiIndex.from_product([["a", "b"], range(30)], names=["season", "gw"])
    values = pd.Series(np.random.default_rng(0).normal(2, 1, 60), index=index)
    low, high = baselines.interval(values)
    assert low < values.mean() < high and high - low < 1.5


def test_recent_change_handles_postponed_and_outdated_weeks():
    season, week, _ = make_season(1)
    played = {2: 90, 3: 180, 4: 270, 5: 360, 6: 450, 8: 540, 9: 630, 10: 720}  # minutes so far; gameweek 7 postponed
    season.weeks = {gw: data.Week(gw, week.table.assign(minutes=m), week.fixtures, gw == 4, week.price, week.team, week.available)
                    for gw, m in played.items()}
    assert season.recent(10, "minutes", 3)[0] == 180  # gameweeks 8 and 9; nobody played in 7
    assert season.recent(8, "minutes", 1)[0] == 0
    assert season.recent(3, "minutes", 3)[0] == 180  # since the start of the season
    assert season.recent(4, "minutes", 1) is None  # this copy is out of date
    assert season.recent(5, "minutes", 1) is None  # so is the one it would be compared with
    assert season.recent(6, "minutes", 1)[0] == 90
