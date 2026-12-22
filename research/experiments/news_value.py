"""
Phase 3 side check: do the points model's projections miss anything the news says?

    uv run python -m research.experiments.news_value

For owned players, the average of (points scored - projected) over the next three gameweeks, by type of news.
A clear gap means the news holds information a chooser could use. Each season's model never saw that season.
"""
import re
import sqlite3
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from research.dataset.build import DECISIONS_DB
from research.dataset.repos import DATA_DIR
from research.llm.news import day_of, days_until_back
from research.sim import points_model
from research.sim.data import load_outcomes, load_season

from .baselines import HORIZON, SEASONS, interval, one_thread

MIN_OWNED = 1.0  # percent


def news_type(status: str, news: str, chance: float, days) -> str:
    if status == "a":
        return "available"
    if status == "u":
        return "left or on loan"
    if status == "s":
        return "suspended"
    if days is not None:
        return "back in 0-7 days" if days <= 7 else "back in 8-21 days" if days <= 21 else "back in 22+ days"
    if re.search("unknown return", news, re.IGNORECASE):
        return "unknown return date"
    return f"doubtful, {chance:.0f}%" if chance and chance > 0 else "other, 0% or none"


def errors(name: str) -> pd.DataFrame:
    season = load_season(name)
    outcomes = load_outcomes(season)
    model = points_model.train([(s, load_outcomes(s)) for s in map(load_season, SEASONS) if s.name != name])
    _, far = points_model.project(model, season)
    with sqlite3.connect(DECISIONS_DB) as db:
        deadlines = dict(db.execute("SELECT gw, deadline FROM weeks WHERE season=?", (name,)))
    rows = []
    for gw, projected in far.items():
        week, gws = season.weeks[gw], range(gw, gw + HORIZON)
        if week.old_copy or gws[-1] > max(outcomes.points):
            continue
        actual = sum(outcomes.points[g] for g in gws if g in outcomes.points)
        today = day_of(deadlines[gw])
        for p in np.flatnonzero((week.table["selected_pct"].fillna(0) >= MIN_OWNED).to_numpy()):
            row = week.table.iloc[p]
            days = days_until_back(row["news"], today)
            rows.append({"season": name, "gw": gw, "type": news_type(row["status"], row["news"], row["chance_next"], days),
                         "projected": projected[p], "actual": actual[p], "error": actual[p] - projected[p]})
    return pd.DataFrame(rows)


def main() -> None:
    with ProcessPoolExecutor(len(SEASONS), initializer=one_thread) as pool:
        table = pd.concat(pool.map(errors, SEASONS), ignore_index=True)
    lines = [f"{'news type':<24}{'players':>8}{'projected':>11}{'actual':>8}{'error':>8}   95% interval"]
    for kind, rows in sorted(table.groupby("type"), key=lambda g: -len(g[1])):
        weekly = rows.groupby(["season", "gw"])["error"].mean()
        low, high = interval(weekly)
        lines.append(f"{kind:<24}{len(rows):>8}{rows['projected'].mean():>11.2f}{rows['actual'].mean():>8.2f}"
                     f"{rows['error'].mean():>+8.2f}   [{low:+.2f}, {high:+.2f}]")
    text = "\n".join(lines)
    (DATA_DIR / "experiments" / "news_value.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
