"""Random squads that look like real ones: legal, near the budget, players drawn by ownership."""
from typing import List

import numpy as np

from .data import Season
from .engine import MAX_PER_CLUB, SQUAD_SHAPE, Squad

COST_RANGE = (950, 1035)  # tenths; squads start at £100m and slowly gain value
MAX_BANK = 25


def random_squads(season: Season, gw: int, count: int, rng: np.random.Generator) -> List[Squad]:
    """Injured and doubtful players are included, as in real squads. Players who left the league are not."""
    week = season.weeks[gw]
    owned = week.table["selected_pct"].fillna(0).to_numpy(float) + 0.01
    owned = np.where(week.table["status"].isin(["a", "d", "i", "s"]), owned, 0.0)
    position = np.array(season.position)
    groups = [(np.flatnonzero((position == pos) & (owned > 0)), n) for pos, n in SQUAD_SHAPE.items()]
    squads: List[Squad] = []
    while len(squads) < count:
        players = np.concatenate([rng.choice(g, n, replace=False, p=owned[g] / owned[g].sum()) for g, n in groups])
        cost = int(week.price[players].sum())
        if not COST_RANGE[0] <= cost <= COST_RANGE[1] or np.bincount(week.team[players]).max() > MAX_PER_CLUB:
            continue
        squads.append(Squad(tuple(int(p) for p in players), tuple(int(x) for x in week.price[players]),
                            int(rng.integers(0, MAX_BANK + 1))))
    return squads
