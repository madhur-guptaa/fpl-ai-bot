import pandas as pd
import pytest

from fpl_bot import optimizer as fo


# --- money -------------------------------------------------------------------

def test_money_helpers():
    assert fo.to_tenths(6.5) == 65 and fo.to_tenths(10.1) == 101 and fo.to_tenths(4.3) == 43  # float-safe
    assert fo.fmt_money(65) == "£6.5m"


@pytest.mark.parametrize("purchase, current, expected", [
    (50, 50, 50),   # unchanged
    (50, 53, 51),   # keep half of a 0.3 rise, rounded down
    (50, 54, 52),
    (50, 47, 47),   # falls passed on in full
])
def test_selling_price(purchase, current, expected):
    assert fo.selling_price_tenths(purchase, current) == expected


# --- projections -------------------------------------------------------------

def _fixtures(rows):
    return pd.DataFrame(rows, columns=["gameweek", "home_team_id", "away_team_id", "home_difficulty", "away_difficulty"])


def test_projection_uses_each_side_difficulty_blanks_and_doubles():
    players = pd.DataFrame([
        {"player_id": 1, "team_id": 1, "status": "a", "form": "4.0", "points_per_game": "6.0"},  # rate 5
        {"player_id": 2, "team_id": 2, "status": "a", "form": "4.0", "points_per_game": "6.0"},
        {"player_id": 3, "team_id": 3, "status": "a", "form": "4.0", "points_per_game": "6.0"},
    ])
    # GW1: team 1 home (FDR 2) vs team 2 away (FDR 5); team 3 blanks. GW2: team 3 plays twice.
    fixtures = _fixtures([(1, 1, 2, 2, 5), (2, 3, 1, 3, 3), (2, 2, 3, 3, 3)])
    gw1 = fo.project_points(players, fixtures, next_gw=1, horizon=1)
    assert gw1[1] == pytest.approx(5 * 1.1)
    assert gw1[2] == pytest.approx(5 * 0.7)
    assert gw1[3] == 0.0
    gw2 = fo.project_points(players, fixtures, next_gw=2, horizon=1)
    assert gw2[3] == pytest.approx(10.0)


def test_projection_availability():
    players = pd.DataFrame([
        {"player_id": 1, "team_id": 1, "status": "i", "form": "6", "points_per_game": "6"},
        {"player_id": 2, "team_id": 1, "status": "d", "form": "6", "points_per_game": "6"},
        {"player_id": 3, "team_id": 1, "status": "u", "form": "6", "points_per_game": "6"},
    ])
    fixtures = _fixtures([(1, 1, 2, 3, 3), (2, 1, 2, 3, 3)])
    pts = fo.project_points(players, fixtures, next_gw=1, horizon=2)
    assert pts[1] == pytest.approx(0 + 6 * 0.5)       # injured: out next GW, 50% after
    assert pts[2] == pytest.approx(6 * 0.5 + 6 * 0.75)
    assert pts[3] == 0.0                              # left the club


# --- free transfers ----------------------------------------------------------

def _history(events, chips=()):
    return {"current": [{"event": e, "event_transfers": t} for e, t in events],
            "chips": [{"name": n, "event": e} for n, e in chips]}


@pytest.mark.parametrize("events, chips, expected", [
    ([], (), 1),
    ([(1, 15)], (), 1),                                   # GW1 transfers are unlimited
    ([(1, 0), (2, 0)], (), 2),
    ([(1, 0)] + [(g, 0) for g in range(2, 15)], (), 5),   # capped at 5
    ([(1, 0), (2, 0), (3, 2)], (), 1),
    ([(1, 0), (2, 0), (3, 3)], (), 1),                    # took a hit: floor at 0, then +1
    ([(1, 0), (2, 0), (3, 9)], [("wildcard", 3)], 2),     # chip week keeps the count
    ([(5, 3), (6, 0)], (), 2),                            # joined late
])
def test_estimate_free_transfers(events, chips, expected):
    assert fo.estimate_free_transfers(_history(events, chips)) == expected


# --- starting XI and transfers -----------------------------------------------

def test_best_xi_points(squad, projections):
    # GK 10; best 3-5-2 / 4-4-2 = DEF 9+8+7 (+2), MID 12+11+10+3 (+2), FWD 9+8
    assert fo.best_xi_points(squad, projections) == 89.0


def test_bench_upgrade_counts_only_xi_gain(squad, players, projections, team_names):
    ranked = fo.rank_transfers(squad, players, projections, bank=0, team_names=team_names)
    backup_gk = next(s for s in ranked if s.out_name == "P2")
    assert backup_gk.in_name == "BenchGK"
    assert backup_gk.gain == 0.5   # displaces the 10-pt starter by 0.5, not the 1-pt backup by 9.5


def test_rank_respects_status_budget_and_ordering(squad, players, projections, team_names):
    ranked = fo.rank_transfers(squad, players, projections, bank=0, team_names=team_names)
    incoming = {s.in_name for s in ranked}
    assert "InjFwd" not in incoming and "PricyMid" not in incoming
    assert all(s.bank_after >= 0 for s in ranked)
    assert [s.gain for s in ranked] == sorted((s.gain for s in ranked), reverse=True)


def test_club_limit(squad, players, projections, team_names):
    squad.loc[squad.player_id.isin([20, 21, 22]), "team_id"] = 91   # three from BigDef's club
    ranked = fo.rank_transfers(squad, players, projections, 0, team_names)
    assert all(s.in_name != "BigDef" or s.out_id in (20, 21, 22) for s in ranked)


def test_plan_uses_free_transfers_and_banks_small_gains(squad, players, projections, team_names):
    base = fo.best_xi_points(squad, projections)
    plan, after = fo.plan_transfers(squad, players, projections, 0, team_names, free_transfers=5)
    assert {s.in_name for s in plan} == {"BigDef", "BigFwd"}   # BenchGK's +0.5 is below the threshold
    assert fo.best_xi_points(after, projections) == pytest.approx(base + sum(s.gain for s in plan))
    assert after.player_id.nunique() == 15

    one, _ = fo.plan_transfers(squad, players, projections, 0, team_names, free_transfers=1)
    assert len(one) == 1 and one[0].in_name == plan[0].in_name
    assert fo.plan_transfers(squad, players, projections, 0, team_names, free_transfers=0)[0] == []


def test_format_recommendations(squad, players, projections, team_names):
    plan, after = fo.plan_transfers(squad, players, projections, 0, team_names, free_transfers=5)
    captains = fo.suggest_captains(after, projections)
    text = fo.format_recommendations(plan, [], captains, 0, 5, 16)
    assert "Transfer plan (2 moves, make all of them" in text
    assert "Free transfers: 5" in text and "Captain (after the transfers)" in text

    single = fo.format_recommendations(plan[:1], plan[1:], captains, 0, 1, 16)
    assert "Transfer plan (1 move)" in single and "Alt A." in single

    none = fo.format_recommendations([], [], captains, 0, 1, 16)
    assert "saving the free transfer" in none
