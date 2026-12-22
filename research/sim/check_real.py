"""
Scores real managers' teams with the simulator and compares them with FPL's official points.

    uv run python -m research.sim.check_real 5 10 16

Uses the managers followed by the collector (their IDs stay in data/research/, which git ignores).
Chip weeks that change the scoring (Triple Captain, Bench Boost) are left out.
"""
import json
import random
import sys
from pathlib import Path

from collector.collector import Client, NotFound
from research.dataset.repos import DATA_DIR

from .data import load_outcomes, load_season
from .engine import Lineup, score_lineup

SEASON = "2026-27"
MANAGERS = Path.home() / "fpl-collector-data" / SEASON / "managers.json"
CACHE = DATA_DIR / "real_picks"
MANAGERS_PER_GAMEWEEK = 60


def official_lineup(picks: dict, index: dict) -> Lineup:
    """The team as set at the deadline: undo the automatic substitutions FPL has already applied."""
    ordered = [p["element"] for p in sorted(picks["picks"], key=lambda p: p["position"])]
    for sub in reversed(picks["automatic_subs"]):
        i, o = ordered.index(sub["element_in"]), ordered.index(sub["element_out"])
        ordered[i], ordered[o] = ordered[o], ordered[i]
    captain = next(p["element"] for p in picks["picks"] if p["is_captain"])
    vice = next(p["element"] for p in picks["picks"] if p["is_vice_captain"])
    ordered = [index[e] for e in ordered]
    return Lineup(ordered[:11], ordered[11:], index[captain], index[vice])


def main(gws) -> None:
    ids = [m["entry"] for m in json.loads(MANAGERS.read_text())["managers"]]
    CACHE.mkdir(parents=True, exist_ok=True)
    # Looks at the rules only, not at any method's decisions, so the final test stays unseen.
    season = load_season(SEASON, final_test=True)
    outcomes = load_outcomes(season, final_test=True)
    index = {int(pid): i for i, pid in enumerate(season.ids)}
    client = Client()

    def fetch(job):
        manager, gw = job
        path = CACHE / f"{manager}_{gw}.json"
        if not path.exists():
            try:
                path.write_text(json.dumps(client.get_json(f"entry/{manager}/event/{gw}/picks/")))
            except NotFound:
                return None
        return gw, json.loads(path.read_text())

    jobs = [(m, gw) for gw in gws for m in random.Random(gw).sample(ids, min(MANAGERS_PER_GAMEWEEK, len(ids)))]
    teams = [t for t in map(fetch, jobs) if t]  # one at a time: the client's rate limit is not thread-safe
    same, checked, subs, misses = 0, 0, 0, []
    for gw, picks in teams:
        if picks["active_chip"] in ("3xc", "bboost"):
            continue
        checked += 1
        subs += bool(picks["automatic_subs"])
        ours = score_lineup(official_lineup(picks, index), season.position, outcomes.points[gw], outcomes.minutes[gw])
        official = picks["entry_history"]["points"]
        same += ours == official
        if ours != official:
            misses.append((gw, ours, official, len(picks["automatic_subs"])))
    print(f"{same}/{checked} teams match FPL's points exactly ({subs} had automatic substitutions)")
    print("(gameweek, ours, official, automatic subs):", misses[:20])


if __name__ == "__main__":
    main([int(g) for g in sys.argv[1:]] or [5, 10, 16])
