"""
Phase 2, gate 2: do the app's transfers gain points, and does a better projection gain more?

    uv run python -m research.experiments.baselines

Single decision: random squads each gameweek with one free transfer; points over the next three gameweeks,
with the lineup re-picked weekly. Full season: the same starting squads played to the end.
Each season is projected by a points model trained on the other three. Final-test seasons are locked.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.dataset.repos import DATA_DIR
from research.sim import engine, points_model, projections, squads
from research.sim.data import load_outcomes, load_season

SEASONS = ("2020-21", "2021-22", "2022-23", "2023-24")
VALIDATION = "2023-24"
HORIZON = projections.HORIZON
SQUADS_PER_WEEK = 200
SEASON_SQUADS = 80
OPTIONS = 10
METHODS = {  # name -> (projection, makes transfers)
    "B0 no transfers": ("app", False), "B1 app planner": ("app", True), "B2 FPL expected points": ("fpl", True),
    "B3 points model, no transfers": ("model", False), "B3 points model": ("model", True)}
WORKERS = 8


def one_thread() -> None:
    """Worker start-up: the model library would otherwise start a thread per core in every worker."""
    threadpool_limits(1)


def run_season(name: str) -> Dict[str, pd.DataFrame]:
    season = load_season(name)
    outcomes = load_outcomes(season)
    others = [load_season(s) for s in SEASONS if s != name]
    model = points_model.train([(s, load_outcomes(s)) for s in others])
    near = {"app": projections.for_season(season, projections.app, 1),
            "fpl": projections.for_season(season, projections.fpl_expected, 1)}
    far = {"app": projections.for_season(season, projections.app, HORIZON),
           "fpl": projections.for_season(season, projections.fpl_expected, HORIZON)}
    near["model"], far["model"] = points_model.project(model, season)
    order = {k: {gw: np.argsort(-p, kind="stable") for gw, p in v.items()} for k, v in far.items()}
    return {"single": single_decisions(season, outcomes, near, far, order),
            "season": full_season(season, outcomes, near, far, order),
            "accuracy": accuracy(season, outcomes, near)}


def single_decisions(season, outcomes, near, far, order) -> pd.DataFrame:
    rows = []
    for gw, week in season.weeks.items():
        gws = range(gw, gw + HORIZON)
        if gw < points_model.FIRST_GW or gw + HORIZON - 1 > max(outcomes.points):
            continue
        for i, squad in enumerate(squads.random_squads(season, gw, SQUADS_PER_WEEK, np.random.default_rng(gw))):
            row = {"season": season.name, "gw": gw, "squad": i, "old_copy": week.old_copy}
            for method, (key, transfers) in METHODS.items():
                players, moves = squad.players, []
                if transfers:
                    moves, after = engine.plan(squad, season, week, far[key][gw], order[key][gw])
                    players = after.players
                row[method] = engine.points_over(players, season, outcomes, near[key], gws)
                if transfers:
                    row[f"{method} | moved"] = len(moves)
            # What choosing well among the points model's options could be worth, with hindsight.
            ranked = engine.rank_moves(squad, season, week, far["model"][gw], order["model"][gw])[:OPTIONS]
            scores = [row["B3 points model, no transfers"]] + [
                engine.points_over(engine.apply_move(squad, m, week).players, season, outcomes, near["model"], gws)
                for m in ranked]
            row["B5 hindsight, top 10 or save"] = max(scores)
            row["Random option, top 10 or save"] = float(np.mean(scores))
            rows.append(row)
    return pd.DataFrame(rows)


def full_season(season, outcomes, near, far, order) -> pd.DataFrame:
    rows, first = [], points_model.FIRST_GW
    for i, start in enumerate(squads.random_squads(season, first, SEASON_SQUADS, np.random.default_rng(999))):
        for method, (key, transfers) in METHODS.items():
            squad = start
            for gw in (g for g in season.weeks if g >= first):
                if transfers:
                    _, squad = engine.plan(squad, season, season.weeks[gw], far[key][gw], order[key][gw])
                points = engine.points_over(squad.players, season, outcomes, near[key], [gw])
                rows.append({"season": season.name, "gw": gw, "squad": i, "method": method, "points": points})
                squad = engine.next_gameweek(squad, season)
    return pd.DataFrame(rows)


def accuracy(season, outcomes, near) -> pd.DataFrame:
    """Error of next-gameweek projections for players who are likely to matter (owned by at least 1%)."""
    rows = []
    for key, by_week in near.items():
        errors, ranks = [], []
        for gw, projected in by_week.items():
            if gw < points_model.FIRST_GW or gw not in outcomes.points:
                continue
            keep = (season.weeks[gw].table["selected_pct"].fillna(0) >= 1).to_numpy()
            actual = outcomes.points[gw][keep]
            errors.append(np.mean((projected[keep] - actual) ** 2))
            ranks.append(pd.Series(projected[keep]).corr(pd.Series(actual), method="spearman"))
        rows.append({"season": season.name, "projection": key, "rmse": np.sqrt(np.mean(errors)), "rank_corr": np.mean(ranks)})
    return pd.DataFrame(rows)


def interval(weekly: pd.Series, level: float = 0.95, draws: int = 4000) -> List[float]:
    """Bootstrap over blocks of HORIZON consecutive gameweeks, because their results overlap."""
    blocks = [g.to_numpy()[i:i + HORIZON] for _, g in weekly.groupby(level="season") for i in range(0, len(g), HORIZON)]
    sums, sizes = np.array([b.sum() for b in blocks]), np.array([len(b) for b in blocks])
    pick = np.random.default_rng(0).integers(0, len(blocks), (draws, len(blocks)))
    means = sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)
    return [float(q) for q in np.quantile(means, [(1 - level) / 2, (1 + level) / 2])]


def compare(weekly: pd.DataFrame, a: str, b: str) -> str:
    diff = weekly[a] - weekly[b]
    low, high = interval(diff)
    return f"{diff.mean():+6.2f}  [{low:+.2f}, {high:+.2f}]"


def report(single: pd.DataFrame, season: pd.DataFrame, accuracies: pd.DataFrame) -> str:
    lines = ["Projection accuracy, next gameweek:",
             accuracies.groupby("projection")[["rmse", "rank_corr"]].mean().round(3).to_string()]
    pairs = [("B1 app planner", "B0 no transfers"), ("B2 FPL expected points", "B0 no transfers"),
             ("B3 points model, no transfers", "B0 no transfers"), ("B3 points model", "B0 no transfers"),
             ("B3 points model", "B1 app planner"), ("B3 points model", "B3 points model, no transfers"),
             ("B3 points model", "Random option, top 10 or save"), ("B5 hindsight, top 10 or save", "B3 points model")]
    for title, rows in (("four seasons", single), (f"{VALIDATION} only", single[single["season"] == VALIDATION]),
                        ("four seasons, without old copies", single[~single["old_copy"]])):
        weekly = rows.groupby(["season", "gw"])[[c for c in rows if c[0] in "BR"]].mean()
        lines += ["", f"Single decision, points over {HORIZON} gameweeks, {title} ({len(weekly)} gameweeks); 95% interval:"]
        lines += [f"  {a:<30} vs {b:<30} {compare(weekly, a, b)}" for a, b in pairs]
    moved = [c for c in single if c.endswith("| moved")]
    lines += ["", "Share of weeks with a transfer:", single[moved].mean().round(2).to_string()]
    totals = season.groupby(["season", "method", "squad"])["points"].sum().groupby(["method", "season"]).mean().unstack()
    totals["mean"] = totals.mean(axis=1)
    lines += ["", "Full season (from gameweek 2, no chips), average points:", totals.round(0).astype(int).to_string()]
    weekly = season.groupby(["season", "gw", "method"])["points"].mean().unstack()
    for a, b in pairs[:6]:
        lines.append(f"  per gameweek: {a:<30} vs {b:<30} {compare(weekly, a, b)}")
    return "\n".join(lines)


def main() -> None:
    started = time.time()
    with ProcessPoolExecutor(WORKERS, initializer=one_thread) as pool:
        results = list(pool.map(run_season, SEASONS))
    tables = {k: pd.concat([r[k] for r in results], ignore_index=True) for k in results[0]}
    out = DATA_DIR / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"baselines_{name}.csv", index=False)
    text = report(tables["single"], tables["season"], tables["accuracy"])
    (out / "baselines.txt").write_text(text + "\n")
    config = {"squads_per_week": SQUADS_PER_WEEK, "season_squads": SEASON_SQUADS, "seconds": round(time.time() - started)}
    (out / "baselines.json").write_text(json.dumps(config))
    print(text, "\n", config)


if __name__ == "__main__":
    main()
