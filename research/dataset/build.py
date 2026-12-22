"""
Builds two SQLite files under data/research/:

  decisions.sqlite  what a manager could see before each deadline (weeks, players, fixtures)
  results.sqlite    what happened afterwards (results)

They are separate files so that decision code, which opens only the first, cannot see a result.

    uv run python -m research.dataset.build            # update the clones and rebuild everything
    uv run python -m research.dataset.build 2025-26    # rebuild some seasons
"""
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import pandas as pd

from . import repos

DECISIONS_DB = repos.DATA_DIR / "decisions.sqlite"
RESULTS_DB = repos.DATA_DIR / "results.sqlite"
DEADLINE_BEFORE_KICKOFF = timedelta(minutes=90)
FIXTURES_AHEAD = 6  # gameweeks of fixtures kept with each decision
POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}  # 5 was the 2024-25 assistant manager
CORE_POSITIONS = {"Goalkeeper": "GK", "Defender": "DEF", "Midfielder": "MID", "Forward": "FWD"}
SEASONS_AT_ONCE = 4
WORKERS = 4  # gameweeks at once within a season

# Column in the source files -> ours. Missing ones (xG before 2022-23) are left empty.
PLAYER_COLUMNS = {
    "id": "player_id", "web_name": "name", "status": "status", "news": "news", "news_added": "news_added",
    "chance_of_playing_next_round": "chance_next", "form": "form", "points_per_game": "ppg", "ep_next": "ep_next",
    "total_points": "total_points", "minutes": "minutes", "starts": "starts", "goals_scored": "goals",
    "assists": "assists", "clean_sheets": "clean_sheets", "expected_goals": "xg", "expected_assists": "xa",
    "selected_by_percent": "selected_pct", "transfers_in_event": "transfers_in", "transfers_out_event": "transfers_out",
    "penalties_order": "penalties_order",
}


@dataclass(frozen=True)
class Season:
    name: str  # '2025-26'
    source: str  # repo holding the dated player copies

    @property
    def core_dir(self) -> str:
        start = int(self.name[:4])
        return f"data/{start}-{start + 1}"

    @property
    def vaastav_dir(self) -> str:
        return f"data/{self.name}"


SEASONS = [Season(s, "vaastav") for s in ("2020-21", "2021-22", "2022-23", "2023-24", "2024-25")] + [
    Season(s, "core") for s in ("2025-26", "2026-27")]


# ------------------------------------------------------------------------------
# Deadlines
# ------------------------------------------------------------------------------

def deadlines_from_fixtures(fixtures: pd.DataFrame) -> Dict[int, datetime]:
    """Gameweek -> deadline, 90 minutes before its first kick-off."""
    played = fixtures.dropna(subset=["event", "kickoff_time"])
    first = pd.to_datetime(played["kickoff_time"], utc=True).groupby(played["event"].astype(int)).min()
    return {int(gw): (t - DEADLINE_BEFORE_KICKOFF).to_pydatetime() for gw, t in first.items()}


def deadlines(season: Season) -> Dict[int, datetime]:
    if season.source == "vaastav":
        return deadlines_from_fixtures(repos.read_csv("vaastav", "HEAD", f"{season.vaastav_dir}/fixtures.csv"))
    summary = repos.read_csv("core", "HEAD", f"{season.core_dir}/gameweek_summaries.csv")
    times = pd.to_datetime(summary["deadline_time"], utc=True)
    return {int(gw): t.to_pydatetime() for gw, t in sorted(zip(summary["id"], times))}


# ------------------------------------------------------------------------------
# What a manager could see
# ------------------------------------------------------------------------------

def _tidy_players(raw: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({ours: raw[theirs] if theirs in raw else None for theirs, ours in PLAYER_COLUMNS.items()})
    out["news"] = out["news"].fillna("").astype(str).str.strip()
    return out


def players_vaastav(season: Season, sha: str) -> pd.DataFrame:
    raw = repos.read_csv("vaastav", sha, f"{season.vaastav_dir}/players_raw.csv")
    return _tidy_players(raw).assign(team_id=raw["team"], position=raw["element_type"].map(POSITIONS),
                                     price=raw["now_cost"]).dropna(subset=["position"])


def players_core(season: Season, sha: str) -> pd.DataFrame:
    """playerstats.csv keeps one row per player and gameweek; the newest gameweek is the state at that commit."""
    raw = repos.read_csv("core", sha, f"{season.core_dir}/playerstats.csv")
    raw = raw[raw["gw"] == raw["gw"].max()].drop_duplicates("id", keep="last")
    info = repos.read_csv("core", sha, f"{season.core_dir}/players.csv").drop_duplicates("player_id", keep="last")
    teams = repos.read_csv("core", sha, f"{season.core_dir}/teams.csv").set_index("code")["id"]
    info = info.set_index("player_id")
    return _tidy_players(raw).assign(
        name=raw["id"].map(info["web_name"]),
        team_id=raw["id"].map(info["team_code"]).map(teams),
        position=raw["id"].map(info["position"]).map(CORE_POSITIONS),
        price=(raw["now_cost"] * 10).round(),
    ).dropna(subset=["position", "team_id"])


def fixtures_vaastav(season: Season, when: datetime) -> pd.DataFrame:
    """The newest fixture list published before `when`, without any scores."""
    path = f"{season.vaastav_dir}/fixtures.csv"
    commit = repos.last_commit_before("vaastav", path, when)
    if commit is None:
        return pd.DataFrame(columns=["event", "kickoff", "home_id", "away_id", "home_difficulty", "away_difficulty"])
    raw = repos.read_csv("vaastav", commit[1], path)
    return raw.rename(columns={"kickoff_time": "kickoff", "team_h": "home_id", "team_a": "away_id",
                               "team_h_difficulty": "home_difficulty", "team_a_difficulty": "away_difficulty"})[
        ["event", "kickoff", "home_id", "away_id", "home_difficulty", "away_difficulty"]]


def fixtures_core(season: Season, sha: str, gw: int, when: datetime) -> pd.DataFrame:
    """Schedule from the Core repo at `sha`; difficulty ratings from the newest earlier vaastav list."""
    teams = repos.read_csv("core", sha, f"{season.core_dir}/teams.csv").set_index("code")["id"]
    root = f"{season.core_dir}/By Gameweek"
    present = set(repos.list_dir("core", sha, root))
    wanted = ["match_id", "kickoff_time", "home_team", "away_team"]  # never the scores
    parts = [repos.read_csv("core", sha, f"{root}/GW{g}/fixtures.csv")[wanted].assign(event=g)
             for g in range(gw, gw + FIXTURES_AHEAD)
             if f"GW{g}" in present and "fixtures.csv" in repos.list_dir("core", sha, f"{root}/GW{g}")]
    if not parts:
        return fixtures_vaastav(season, when)
    raw = pd.concat(parts)
    raw = raw[raw["match_id"].astype(str).str.contains("-prem-")]  # also has cups and Europe
    out = pd.DataFrame({"event": raw["event"], "kickoff": raw["kickoff_time"],
                        "home_id": raw["home_team"].map(teams), "away_id": raw["away_team"].map(teams)})
    rated = fixtures_vaastav(season, when)[["home_id", "away_id", "home_difficulty", "away_difficulty"]]
    return out.merge(rated.drop_duplicates(["home_id", "away_id"]), on=["home_id", "away_id"], how="left")


def build_week(season: Season, gw: int, deadline: datetime, previous: Optional[datetime]) -> Dict[str, pd.DataFrame]:
    """Everything visible before one deadline. Uses only commits made before it."""
    repo, path = (("vaastav", f"{season.vaastav_dir}/players_raw.csv") if season.source == "vaastav"
                  else ("core", f"{season.core_dir}/playerstats.csv"))
    commit = repos.last_commit_before(repo, path, deadline)
    if commit is None:
        return {}
    taken, sha = commit
    key = {"season": season.name, "gw": gw}
    if repo == "vaastav":
        players, fixtures = players_vaastav(season, sha), fixtures_vaastav(season, deadline)
    else:
        players, fixtures = players_core(season, sha), fixtures_core(season, sha, gw, deadline)
    fixtures = fixtures[fixtures["event"].between(gw, gw + FIXTURES_AHEAD - 1)]
    week = pd.DataFrame([{**key, "deadline": deadline.isoformat(), "copy_time": taken.isoformat(),
                          "hours_before": round((deadline - taken).total_seconds() / 3600, 1),
                          # Taken before the previous deadline: last gameweek is missing from it entirely.
                          "old_copy": int(previous is not None and taken < previous),
                          "source": repo, "sha": sha}])
    return {"weeks": week, "players": players.assign(**key), "fixtures": fixtures.assign(**key)}


# ------------------------------------------------------------------------------
# What happened
# ------------------------------------------------------------------------------

RESULT_COLUMNS = {"total_points": "points", "minutes": "minutes", "goals_scored": "goals", "assists": "assists",
                  "clean_sheets": "clean_sheets", "bonus": "bonus", "expected_goals": "xg", "expected_assists": "xa"}


def results_vaastav(season: Season) -> pd.DataFrame:
    """Per player and gameweek, with double gameweeks added up."""
    folder = f"{season.vaastav_dir}/gws"
    gws = sorted(int(f[2:-4]) for f in repos.list_dir("vaastav", "HEAD", folder)
                 if f.startswith("gw") and f[2:-4].isdigit())
    frames = []
    for gw in gws:
        raw = repos.read_csv("vaastav", "HEAD", f"{folder}/gw{gw}.csv")
        raw = raw[raw["position"] != "AM"] if "position" in raw else raw
        have = {k: v for k, v in RESULT_COLUMNS.items() if k in raw}
        summed = raw.groupby("element")[list(have)].sum().rename(columns=have)
        summed["matches"] = raw.groupby("element").size()
        frames.append(summed.reset_index(names="player_id").assign(gw=gw))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["player_id", "gw"])


def results_core(season: Season, gws: List[int]) -> pd.DataFrame:
    """Points per finished gameweek; the season totals in these files are differenced to get minutes etc."""
    stats = repos.read_csv("core", "HEAD", f"{season.core_dir}/playerstats.csv")
    stats = stats.sort_values(["id", "gw"]).drop_duplicates(["id", "gw"], keep="last")
    totals = {k: v for k, v in RESULT_COLUMNS.items() if k in stats and k != "total_points"}
    weekly = stats.groupby("id")[list(totals)].diff().fillna(stats[list(totals)])
    out = weekly.rename(columns=totals).assign(player_id=stats["id"], gw=stats["gw"], points=stats["event_points"])
    return out[out["gw"].isin(gws)]


def results(season: Season) -> pd.DataFrame:
    found = results_vaastav(season)
    if season.source == "core":
        summary = repos.read_csv("core", "HEAD", f"{season.core_dir}/gameweek_summaries.csv")
        done = summary[(summary["finished"].astype(str) == "True") & (summary["data_checked"].astype(str) == "True")]
        missing = sorted(set(done["id"].astype(int)) - set(found["gw"].astype(int)))
        found = pd.concat([found[found["gw"].isin(done["id"])].assign(source="vaastav"),
                           results_core(season, missing).assign(source="core")])
    else:
        found = found.assign(source="vaastav")
    return found.assign(season=season.name)


# ------------------------------------------------------------------------------
# Build
# ------------------------------------------------------------------------------

def build_season(season: Season, now: datetime) -> Dict[str, pd.DataFrame]:
    times = {gw: t for gw, t in deadlines(season).items() if t < now}
    order = sorted(times)
    with ThreadPoolExecutor(WORKERS) as pool:
        weeks = list(pool.map(lambda i: build_week(season, order[i], times[order[i]],
                                                   times[order[i - 1]] if i else None), range(len(order))))
    tables = {name: pd.concat([w[name] for w in weeks if w], ignore_index=True)
              for name in ("weeks", "players", "fixtures")}
    tables["results"] = results(season)
    return tables


def _replace(db, table: str, season: str, rows: pd.DataFrame) -> None:
    exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
    if exists:
        db.execute(f"DELETE FROM {table} WHERE season=?", (season,))
    rows.to_sql(table, db, if_exists="append", index=False)


def main(names: List[str]) -> None:
    repos.update_clones()
    chosen = [s for s in SEASONS if not names or s.name in names]
    now = datetime.now(timezone.utc)
    with ThreadPoolExecutor(SEASONS_AT_ONCE) as pool:
        built = list(pool.map(lambda s: build_season(s, now), chosen))
    for season, tables in zip(chosen, built):
        with sqlite3.connect(DECISIONS_DB) as db:
            for name in ("weeks", "players", "fixtures"):
                _replace(db, name, season.name, tables[name])
        with sqlite3.connect(RESULTS_DB) as db:
            _replace(db, "results", season.name, tables["results"])
        print(f"{season.name}: {len(tables['weeks'])} gameweeks, {len(tables['players']):,} player rows, "
              f"{len(tables['fixtures']):,} fixture rows, results for {tables['results']['gw'].nunique()}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
