"""
FPL rules and a fast copy of the app's planner (tests check it gives the same answers).

Not modelled, for any method: chips, points hits, and one-off rule changes such as the unlimited
transfers around the 2022 World Cup or the December 2025 transfer top-up.
"""
from dataclasses import dataclass, replace
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from fpl_bot.optimizer import CANDIDATES_PER_PLAYER, MAX_PER_CLUB, MIN_GAIN_PER_TRANSFER, selling_price_tenths

from .data import Outcomes, Season, Week

SQUAD_SHAPE = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
XI_MINIMUM = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
FLEX_PLACES = 4  # outfield places left after the minimums


@dataclass(frozen=True)
class Squad:
    players: Tuple[int, ...]  # 15 dense indices
    paid: Tuple[int, ...]  # purchase prices in tenths, same order
    bank: int  # tenths
    free_transfers: int = 1


class Move(NamedTuple):
    out: int
    into: int
    gain: float  # projected points the best starting XI gains
    bank_after: int


class Lineup(NamedTuple):
    starters: List[int]
    bench: List[int]  # substitution order, goalkeeper first
    captain: int
    vice: int


# ------------------------------------------------------------------------------
# Lineups and scoring
# ------------------------------------------------------------------------------

def pick_lineup(players: Sequence[int], position: Sequence[str], projected: np.ndarray) -> Lineup:
    """The legal XI with the most projected points. With a 2-5-5-3 squad the maximums never bind."""
    ranked = sorted(players, key=lambda p: -projected[p])
    need, starters, rest = dict(XI_MINIMUM), [], []
    for p in ranked:
        if need[position[p]] > 0:
            need[position[p]] -= 1
            starters.append(p)
        else:
            rest.append(p)
    outfield = [p for p in rest if position[p] != "GK"]
    keepers = [p for p in rest if position[p] == "GK"]
    starters = sorted(starters + outfield[:FLEX_PLACES], key=lambda p: -projected[p])
    return Lineup(starters, keepers + outfield[FLEX_PLACES:], starters[0], starters[1])


def score_lineup(lineup: Lineup, position: Sequence[str], points: np.ndarray, minutes: np.ndarray) -> int:
    """Official scoring: automatic substitutions in bench order, and the vice-captain if the captain didn't play."""
    playing = list(lineup.starters)
    unused = list(lineup.bench)
    for p in lineup.starters:
        if minutes[p] > 0:
            continue
        for sub in unused:
            if minutes[sub] <= 0 or (position[sub] == "GK") != (position[p] == "GK"):
                continue
            trial = [position[q] for q in playing if q != p] + [position[sub]]
            if all(trial.count(k) >= n for k, n in XI_MINIMUM.items()):
                playing[playing.index(p)] = sub
                unused.remove(sub)
                break
    total = int(sum(points[p] for p in playing))
    doubled = lineup.captain if minutes[lineup.captain] > 0 else lineup.vice
    return total + int(points[doubled] if minutes[doubled] > 0 else 0)


def _xi_total(values: Dict[str, List[float]]) -> float:
    """Projected points of the best XI, from each position's projections."""
    total, flex = 0.0, []
    for pos, n in XI_MINIMUM.items():
        ranked = sorted(values[pos], reverse=True)
        total += sum(ranked[:n])
        if pos != "GK":
            flex += ranked[n:]
    return total + sum(sorted(flex, reverse=True)[:FLEX_PLACES])


# ------------------------------------------------------------------------------
# Transfers
# ------------------------------------------------------------------------------

def rank_moves(squad: Squad, season: Season, week: Week, projected: np.ndarray,
               order: Optional[np.ndarray] = None) -> List[Move]:
    """
    The best single transfer for each outgoing player, best first; same rules as optimizer.rank_transfers.
    `order`: all players by projection, best first (pass it to avoid sorting once per squad).
    """
    if order is None:
        order = np.argsort(-projected, kind="stable")
    position = season.position
    clubs: Dict[int, int] = {}
    for p in squad.players:
        clubs[week.team[p]] = clubs.get(week.team[p], 0) + 1
    values = {pos: [projected[p] for p in squad.players if position[p] == pos] for pos in SQUAD_SHAPE}
    base = round(_xi_total(values), 1)
    owned = set(squad.players)
    pool = {pos: [p for p in order if position[p] == pos and week.available[p] and p not in owned]
            for pos in SQUAD_SHAPE}

    moves = []
    for p, paid in zip(squad.players, squad.paid):
        pos = position[p]
        budget = squad.bank + selling_price_tenths(paid, int(week.price[p]))
        others = list(values[pos])
        others.remove(projected[p])
        best, best_gain, tried = None, 0.0, 0
        for c in pool[pos]:
            if week.price[c] > budget or clubs.get(week.team[c], 0) - (week.team[c] == week.team[p]) >= MAX_PER_CLUB:
                continue
            tried += 1
            gain = round(round(_xi_total({**values, pos: others + [projected[c]]}), 1) - base, 1)
            if gain > best_gain:
                best, best_gain = c, gain
            # Candidates come best first, so a later one can't gain more.
            if best is not None or tried >= CANDIDATES_PER_PLAYER:
                break
        if best is not None:
            moves.append(Move(p, best, best_gain, budget - int(week.price[best])))
    return sorted(moves, key=lambda m: -m.gain)


def apply_move(squad: Squad, move: Move, week: Week) -> Squad:
    at = squad.players.index(move.out)
    players, paid = list(squad.players), list(squad.paid)
    players[at], paid[at] = move.into, int(week.price[move.into])
    return replace(squad, players=tuple(players), paid=tuple(paid), bank=move.bank_after,
                   free_transfers=squad.free_transfers - 1)


def plan(squad: Squad, season: Season, week: Week, projected: np.ndarray, order: Optional[np.ndarray] = None,
         min_gain: float = MIN_GAIN_PER_TRANSFER) -> Tuple[List[Move], Squad]:
    """The app's plan: take the best move while it gains at least `min_gain`; never a points hit."""
    moves = []
    while squad.free_transfers > 0:
        ranked = rank_moves(squad, season, week, projected, order)
        if not ranked or ranked[0].gain < min_gain:
            break
        moves.append(ranked[0])
        squad = apply_move(squad, ranked[0], week)
    return moves, squad


def next_gameweek(squad: Squad, season: Season) -> Squad:
    return replace(squad, free_transfers=min(season.max_free_transfers, squad.free_transfers + 1))


def points_over(players: Sequence[int], season: Season, outcomes: Outcomes, projections: Dict[int, np.ndarray],
                gws: Sequence[int]) -> int:
    """Points a fixed squad scores over `gws`, with the lineup re-picked each week from that week's projection."""
    total = 0
    for gw in gws:
        if gw in outcomes.points and gw in projections:
            lineup = pick_lineup(players, season.position, projections[gw])
            total += score_lineup(lineup, season.position, outcomes.points[gw], outcomes.minutes[gw])
    return total
