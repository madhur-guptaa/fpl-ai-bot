"""
Phase 2 follow-up: how large a projected gain should a transfer need?

    uv run python -m research.experiments.threshold

The app's 2.0 was set by hand for its own projection. Full seasons are played with several thresholds; the
threshold is chosen on 2020-21 to 2022-23 and checked on 2023-24.
"""
import itertools
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from research.dataset.repos import DATA_DIR
from research.sim import engine, points_model, projections, squads
from research.sim.data import load_outcomes, load_season

from .baselines import HORIZON, SEASONS, VALIDATION, interval, one_thread

THRESHOLDS = (0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
SQUADS = 60
WORKERS = 8


@lru_cache(maxsize=1)
def prepare(name: str):
    season = load_season(name)
    model = points_model.train([(s, load_outcomes(s)) for s in map(load_season, SEASONS) if s.name != name])
    near, far = {"app": projections.for_season(season, projections.app, 1)}, {
        "app": projections.for_season(season, projections.app, HORIZON)}
    near["model"], far["model"] = points_model.project(model, season)
    return season, load_outcomes(season), near, far


def play(job) -> pd.DataFrame:
    name, key = job
    season, outcomes, near, far = prepare(name)
    starts = squads.random_squads(season, points_model.FIRST_GW, SQUADS, np.random.default_rng(999))
    rows = []
    for threshold in THRESHOLDS:
        current = list(starts)
        for gw in (g for g in season.weeks if g >= points_model.FIRST_GW):
            order = np.argsort(-far[key][gw], kind="stable")
            moves_made, points = [], []
            for i, squad in enumerate(current):
                moves, squad = engine.plan(squad, season, season.weeks[gw], far[key][gw], order, threshold)
                moves_made.append(len(moves))
                points.append(engine.points_over(squad.players, season, outcomes, near[key], [gw]))
                current[i] = engine.next_gameweek(squad, season)
            rows.append({"season": name, "projection": key, "threshold": threshold, "gw": gw,
                         "points": np.mean(points), "moves": np.mean(moves_made),
                         "different_players": len({p for s in current for p in s.players})})
    return pd.DataFrame(rows)


def main() -> None:
    jobs = list(itertools.product(SEASONS, ("app", "model")))
    with ProcessPoolExecutor(WORKERS, initializer=one_thread) as pool:
        table = pd.concat(pool.map(play, jobs), ignore_index=True)
    table.to_csv(DATA_DIR / "experiments" / "threshold.csv", index=False)
    keys = ["projection", "threshold"]
    totals = table.groupby(keys + ["season"])["points"].sum().unstack()
    chosen_on = [s for s in SEASONS if s != VALIDATION]
    totals["chosen on"] = totals[chosen_on].mean(axis=1)
    totals["moves/gw"] = table.groupby(keys)["moves"].mean()
    totals["players in use, gw 30+"] = table[table["gw"] >= 30].groupby(keys)["different_players"].mean()
    print(totals.round(2).to_string())
    best = {k: totals.loc[k, "chosen on"].idxmax() for k in ("app", "model")}
    print("\nBest threshold on", ", ".join(chosen_on), "->", best)
    weekly = table.set_index(["season", "gw"])

    def series(key, threshold):
        return weekly[(weekly["projection"] == key) & (weekly["threshold"] == threshold)]["points"]

    for label, a, b in (("model, best vs app, 2.0", ("model", best["model"]), ("app", 2.0)),
                        ("model, best vs app, best", ("model", best["model"]), ("app", best["app"])),
                        ("model, best vs model, 2.0", ("model", best["model"]), ("model", 2.0))):
        diff = series(*a) - series(*b)
        for where, d in (("all four", diff), (VALIDATION, diff[diff.index.get_level_values("season") == VALIDATION])):
            low, high = interval(d)
            print(f"  {label:<27} {where:<9} {d.mean():+.2f} per gameweek [{low:+.2f}, {high:+.2f}]")


if __name__ == "__main__":
    main()
