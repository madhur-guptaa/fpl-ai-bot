"""The research dataset must show only what was public before each deadline. No network needed."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from research.dataset import audit, build, repos

DEADLINE = datetime(2025, 11, 1, 13, 30, tzinfo=timezone.utc)
SEASON = build.Season("2025-26", "core")


def test_commit_at_or_after_the_deadline_is_never_used(monkeypatch):
    history = ((DEADLINE - timedelta(hours=5), "early"), (DEADLINE, "at"), (DEADLINE + timedelta(hours=1), "late"))
    monkeypatch.setattr(repos, "commits", lambda repo, path: history)
    assert repos.last_commit_before("core", "x", DEADLINE)[1] == "early"
    assert repos.last_commit_before("core", "x", DEADLINE - timedelta(days=1)) is None


def test_deadline_is_90_minutes_before_the_first_kickoff():
    fixtures = pd.DataFrame({"event": [1, 1, None], "kickoff_time": ["2024-08-17T11:30:00Z", "2024-08-16T19:00:00Z", None]})
    assert build.deadlines_from_fixtures(fixtures) == {1: datetime(2024, 8, 16, 17, 30, tzinfo=timezone.utc)}


@pytest.fixture
def core_files(monkeypatch):
    """A Core repo with cup matches, two gameweeks of player rows, and scores in the fixture file."""
    files = {
        "teams.csv": pd.DataFrame({"code": [3, 56], "id": [1, 17]}),
        "players.csv": pd.DataFrame({"player_id": [7, 8], "web_name": ["Saka", "Boss"], "team_code": [3, 3],
                                     "position": ["Midfielder", "Manager"]}),
        "playerstats.csv": pd.DataFrame({"id": [7, 7, 8], "gw": [9, 10, 10], "now_cost": [10.1, 10.2, 1.0],
                                         "status": ["a", "d", "a"], "news": [None, "Knock - 75% chance", None],
                                         "event_points": [2, 9, 0], "total_points": [40, 49, 0], "minutes": [700, 790, 0]}),
        "fixtures.csv": pd.DataFrame({"match_id": ["25-26-prem-sunderland-vs-arsenal", "25-26-champions-league-a-vs-b"],
                                      "kickoff_time": [None, None], "home_team": [56, 56], "away_team": [3, 3],
                                      "home_score": [2, 0], "away_score": [2, 0]}),
    }
    monkeypatch.setattr(repos, "read_csv", lambda repo, sha, path: files[path.rsplit("/", 1)[-1]].copy())
    monkeypatch.setattr(repos, "list_dir", lambda repo, sha, path: ["GW10"] if path.endswith("Gameweek") else ["fixtures.csv"])
    monkeypatch.setattr(build, "fixtures_vaastav", lambda season, when: pd.DataFrame(
        {"home_id": [17], "away_id": [1], "home_difficulty": [5], "away_difficulty": [3]}))


def test_core_players_use_the_newest_row_and_tenths(core_files):
    players = build.players_core(SEASON, "sha")
    assert players[["player_id", "name", "position", "team_id", "price", "status", "news"]].values.tolist() == [
        [7, "Saka", "MID", 1, 102, "d", "Knock - 75% chance"]]


def test_fixtures_are_league_only_and_carry_no_scores(core_files):
    fixtures = build.fixtures_core(SEASON, "sha", 10, DEADLINE)
    assert len(fixtures) == 1 and fixtures.iloc[0]["home_difficulty"] == 5
    assert not [c for c in fixtures if "score" in c]


def test_weekly_minutes_come_from_differences_of_season_totals(core_files):
    rows = build.results_core(SEASON, [10]).set_index("player_id")
    assert rows.loc[7, "minutes"] == 90 and rows.loc[7, "points"] == 9


def test_single_gameweek_points_are_not_offered_to_decisions():
    assert "event_points" not in build.PLAYER_COLUMNS and "xP" not in build.RESULT_COLUMNS


def _totals(copy_total):
    players = pd.DataFrame({"season": "s", "gw": 3, "player_id": [1], "total_points": [copy_total]})
    results = pd.DataFrame({"season": "s", "gw": [1, 2, 3], "player_id": 1, "points": [2, 5, 9], "minutes": 90})
    return audit.compare_totals(players, results).iloc[0]


def test_audit_spots_stale_and_leaked_copies():
    assert _totals(7)["match"] == 1
    assert _totals(2)["behind"] == 1
    assert _totals(16)["ahead"] == 1  # already contains gameweek 3


def test_gameweek_1_accepts_last_season_or_zeros_but_not_gameweek_1_points():
    assert audit.before_season(pd.Series([0, 0])) and audit.before_season(pd.Series([12, 244]))
    assert not audit.before_season(pd.Series([2, 17]))
