"""
B4: a small statistical model choosing from the same options as the LLM.

    uv run python -m research.llm.option_model

It predicts how many more points an option scores than saving the transfer. Each season is predicted by a
model trained on the other three. "No news" versions show what availability and return dates are worth.
"""
import sqlite3
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from research.dataset.build import DECISIONS_DB
from research.experiments.baselines import SEASONS, VALIDATION, interval
from research.experiments.output import results_dir, save_and_print
from research.sim.points_model import POSITION_CODE, STATUS_CODE

from . import options
from .news import day_of, days_until_back

NUMBERS = ("price", "form", "ppg", "minutes", "minutes_3", "goals", "assists", "xg", "xa", "owned", "next", "projected")
NEWS_FEATURES = ("out_status", "out_chance", "out_back", "out_unknown")
MIN_GAIN = 2.0  # the planner's rule: save the transfer unless it gains this much


def deadlines() -> Dict[tuple, str]:
    with sqlite3.connect(DECISIONS_DB) as db:
        return {(s, g): d for s, g, d in db.execute("SELECT season, gw, deadline FROM weeks")}


def option_table() -> pd.DataFrame:
    """One row per question and option, with the points gained over saving."""
    when, rows = deadlines(), []
    for q, s in zip(options.load("questions"), options.load("scores")):
        assert q["id"] == s["id"]
        today = day_of(when[(q["season"], q["gw"])])
        for rank, (o, points) in enumerate(zip(q["options"], s["options"])):
            row = {"id": q["id"], "season": q["season"], "gw": q["gw"], "squads": q["squads"], "rank": rank,
                   "gain": o["gain"], "bank_after": o["bank_after"], "position": POSITION_CODE[o["out"]["position"]],
                   "points": points - s["save"]}
            for side in ("out", "in"):
                card = o[side]
                row.update({f"{side}_{k}": card[k] for k in NUMBERS})
                row[f"{side}_matches"] = len(card["fixtures"])
                row[f"{side}_difficulty"] = np.mean([f["difficulty"] for f in card["fixtures"]]) if card["fixtures"] else np.nan
            row["out_status"] = STATUS_CODE[o["out"]["status"]]
            row["out_chance"] = 100.0 if o["out"]["chance"] is None else o["out"]["chance"]
            row["out_back"] = days_until_back(o["out"]["news"], today)
            row["out_unknown"] = float("unknown return" in o["out"]["news"].lower())
            rows.append(row)
    return pd.DataFrame(rows).astype({"out_back": float, "out_minutes_3": float, "in_minutes_3": float})


def predict(table: pd.DataFrame, features: List[str]) -> pd.Series:
    out = pd.Series(index=table.index, dtype=float)
    for season in SEASONS:
        train, test = table[table["season"] != season], table["season"] == season
        model = HistGradientBoostingRegressor(max_iter=120, learning_rate=0.04, max_leaf_nodes=8, min_samples_leaf=400,
                                              l2_regularization=20.0, random_state=0)
        model.fit(train[features], train["points"])
        out[test] = model.predict(table.loc[test, features])
    return out


def chosen_points(table: pd.DataFrame, score: pd.Series, save_below: float) -> pd.Series:
    """Points over saving for the best-scored option of each question; 0 when none reaches `save_below`."""
    best = table.loc[score.groupby(table["id"]).idxmax()]
    points = best["points"].where(score[best.index] >= save_below, 0)
    return points.set_axis(best["id"])


def summarise(table: pd.DataFrame, choices: Dict[str, pd.Series], reference: str) -> str:
    questions = table.drop_duplicates("id").set_index("id")[["season", "gw", "squads"]]
    lines = []
    for title, keep in (("four seasons", questions["season"] != ""), (f"{VALIDATION} only", questions["season"] == VALIDATION),
                        ("four seasons, managed squads", questions["squads"] == "managed")):
        lines.append(f"\nPoints per decision against {reference}, {title}; 95% interval [80%]:")
        for name, points in choices.items():
            diff = (points - choices[reference]).reindex(questions.index[keep])
            weekly = diff.groupby([questions["season"][keep], questions["gw"][keep]]).mean()
            (a, b), (c, d) = interval(weekly), interval(weekly, 0.8)
            changed = (diff != 0).mean()
            lines.append(f"  {name:<34}{weekly.mean():+6.2f}  [{a:+.2f}, {b:+.2f}]  [{c:+.2f}, {d:+.2f}]   differs {changed:.0%}")
    return "\n".join(lines)


def main() -> None:
    table = option_table()
    features = [c for c in table if c not in ("id", "season", "gw", "squads", "points", "rank")]
    no_news = [c for c in features if c not in NEWS_FEATURES]
    no_dates = [c for c in features if c not in ("out_back", "out_unknown")]
    choices = {"B3 first pick": chosen_points(table, table["gain"], MIN_GAIN),
               "B4 statistical model": chosen_points(table, predict(table, features), 0),
               "B4 without return dates": chosen_points(table, predict(table, no_dates), 0),
               "B4 without any availability": chosen_points(table, predict(table, no_news), 0)}
    text = summarise(table, choices, "B3 first pick")
    save_and_print("option_model.txt", text)
    pd.DataFrame(choices).to_csv(results_dir() / "option_model.csv")


if __name__ == "__main__":
    main()
