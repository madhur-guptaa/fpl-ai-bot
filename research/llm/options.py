"""
The choices put to every chooser: the points model's top transfers plus "save", for random and managed squads.

    uv run python -m research.llm.options

Writes two files per season to data/research/options/, so a chooser can be given the first without the second:
  questions_<season>.jsonl  the options and everything known about them before the deadline
  scores_<season>.jsonl     points each option went on to score over the next three gameweeks
"""
import json
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from research.dataset.repos import DATA_DIR
from research.experiments.baselines import HORIZON, SEASONS, one_thread
from research.sim import engine, points_model, squads
from research.sim.data import Season, load_outcomes, load_season

OPTIONS_DIR = DATA_DIR / "options"
OPTIONS = 10
RANDOM_SQUADS = 30
MANAGED_SQUADS = 30
MANAGED_FOR = 5  # gameweeks the planner has run a squad before it counts as managed
SAVE = -1


def player_card(season: Season, gw: int, p: int, near: np.ndarray, far: np.ndarray) -> dict:
    """What the public pages showed about a player before the deadline."""
    week = season.weeks[gw]
    row = week.table.iloc[p]
    recent = [season.weeks[g].table["minutes"].iloc[p] for g in (gw, gw - 3) if g in season.weeks and g >= 2]
    minutes_3 = recent[0] - recent[1] if len(recent) == 2 and pd.notna(recent[1]) else row["minutes"]
    fixtures = []
    for fx in week.fixtures.sort_values(["event", "kickoff"]).itertuples():
        if fx.event < gw + HORIZON and week.team[p] in (fx.home_id, fx.away_id):
            home = fx.home_id == week.team[p]
            fixtures.append({"gw": int(fx.event), "home": bool(home), "opponent": int(fx.away_id if home else fx.home_id),
                             "difficulty": int(fx.home_difficulty if home else fx.away_difficulty)})

    def number(column, digits=1):
        return None if pd.isna(row[column]) else round(float(row[column]), digits)

    return {"id": int(season.ids[p]), "name": season.names[p], "position": season.position[p], "team": int(week.team[p]),
            "price": int(week.price[p]), "status": row["status"], "chance": number("chance_next", 0), "news": row["news"] or "",
            "form": number("form"), "ppg": number("ppg"), "minutes": number("minutes", 0), "minutes_3": int(minutes_3 or 0),
            "goals": number("goals", 0), "assists": number("assists", 0), "xg": number("xg"), "xa": number("xa"),
            "owned": number("selected_pct"), "fixtures": fixtures, "next": float(near[p]), "projected": float(far[p])}


def managed_squads(season: Season, far: Dict[int, np.ndarray]) -> Dict[int, List[engine.Squad]]:
    """Squads the planner has run since a random start, as they stand before each gameweek's transfers."""
    current = squads.random_squads(season, points_model.FIRST_GW, MANAGED_SQUADS, np.random.default_rng(2024))
    by_week = {}
    for gw in (g for g in season.weeks if g >= points_model.FIRST_GW):
        by_week[gw] = current
        order = np.argsort(-far[gw], kind="stable")
        after = [engine.plan(s, season, season.weeks[gw], far[gw], order)[1] for s in current]
        current = [engine.next_gameweek(s, season) for s in after]
    return by_week


def build(name: str) -> Tuple[str, int]:
    season = load_season(name)
    outcomes = load_outcomes(season)
    model = points_model.train([(s, load_outcomes(s)) for s in map(load_season, SEASONS) if s.name != name])
    near, far = points_model.project(model, season)
    managed = managed_squads(season, far)
    questions, scores = [], []
    for gw, week in season.weeks.items():
        gws = range(gw, gw + HORIZON)
        if gw < points_model.FIRST_GW or gws[-1] > max(outcomes.points):
            continue
        groups = [("random", squads.random_squads(season, gw, RANDOM_SQUADS, np.random.default_rng(5000 + gw)))]
        if gw >= points_model.FIRST_GW + MANAGED_FOR:
            groups.append(("managed", managed[gw]))
        order = np.argsort(-far[gw], kind="stable")
        for kind, group in groups:
            for i, squad in enumerate(group):
                moves = engine.rank_moves(squad, season, week, far[gw], order)[:OPTIONS]
                key = {"id": f"{name}_{gw}_{kind}_{i}", "season": name, "gw": gw}
                questions.append({**key, "squads": kind, "old_copy": week.old_copy, "horizon": HORIZON, "options": [
                    {"out": player_card(season, gw, m.out, near[gw], far[gw]), "in": player_card(season, gw, m.into, near[gw], far[gw]),
                     "gain": m.gain, "bank_after": m.bank_after} for m in moves]})
                stay = engine.points_over(squad.players, season, outcomes, near, gws)
                scores.append({**key, "save": stay, "options": [
                    engine.points_over(engine.apply_move(squad, m, week).players, season, outcomes, near, gws) for m in moves]})
    OPTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for label, rows in (("questions", questions), ("scores", scores)):
        (OPTIONS_DIR / f"{label}_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return name, len(questions)


def load(kind: str, seasons=SEASONS) -> List[dict]:
    return [json.loads(line) for s in seasons for line in (OPTIONS_DIR / f"{kind}_{s}.jsonl").read_text().splitlines()]


if __name__ == "__main__":
    with ProcessPoolExecutor(len(SEASONS), initializer=one_thread) as workers:
        for season_name, count in workers.map(build, SEASONS):
            print(season_name, count, "questions")
