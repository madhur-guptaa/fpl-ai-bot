"""
Deterministic transfer and captaincy recommendations.

The LLM explains these numbers; it does not choose them. Every transfer suggested
here is legal: same position, affordable from bank + selling price, and within the
3-players-per-club limit. Money is handled in integer tenths (£0.1m units) to avoid
floating-point surprises at budget boundaries.
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd

MAX_PER_CLUB = 3
DEFAULT_HORIZON = 3
MAX_FREE_TRANSFERS = 5
MIN_GAIN_PER_TRANSFER = 2.0  # projected XI points over the horizon; below this, bank the transfer
CANDIDATES_PER_PLAYER = 15  # highest projected replacements tried per outgoing player
# (DEF, MID, FWD) counts allowed in a starting XI alongside one goalkeeper.
FORMATIONS = [(d, m, 10 - d - m) for d in range(3, 6) for m in range(2, 6) if 1 <= 10 - d - m <= 3]

# Scales a player's per-match points rate by fixture difficulty (FPL FDR 1-5).
DIFFICULTY_MULTIPLIER = {1: 1.25, 2: 1.1, 3: 1.0, 4: 0.85, 5: 0.7}

# Chance a player features, by FPL status code:
# a=available, d=doubtful, i=injured, s=suspended, u=unavailable/left, n=ineligible (e.g. loan).
# Next gameweek: injured/suspended players are out. Later gameweeks: they may be back.
AVAILABILITY_NEXT_GW = {"a": 1.0, "d": 0.5}
AVAILABILITY_LATER = {"a": 1.0, "d": 0.75, "i": 0.5, "s": 0.5}


def to_tenths(price_m: float) -> int:
    """£6.5m -> 65."""
    return int(round(float(price_m) * 10))


def fmt_money(tenths: int) -> str:
    return f"£{tenths / 10:.1f}m"


def selling_price_tenths(purchase: int, current: int) -> int:
    """FPL rule: you keep half of any rise (rounded down to £0.1m); falls are passed on in full."""
    if current <= purchase:
        return current
    return purchase + (current - purchase) // 2


# ------------------------------------------------------------------------------
# Projections
# ------------------------------------------------------------------------------

def _team_fixture_multipliers(fixtures_df: pd.DataFrame, gameweek: int) -> Dict[int, float]:
    """Sum of difficulty multipliers per team for one gameweek (0 for blanks, ~2 for doubles)."""
    gw = fixtures_df[fixtures_df["gameweek"] == gameweek]
    totals: Dict[int, float] = {}
    for _, fx in gw.iterrows():
        for team_id, diff in ((fx["home_team_id"], fx["home_difficulty"]),
                              (fx["away_team_id"], fx["away_difficulty"])):
            mult = DIFFICULTY_MULTIPLIER.get(int(diff), 1.0)
            totals[int(team_id)] = totals.get(int(team_id), 0.0) + mult
    return totals


def project_points(players_df: pd.DataFrame, fixtures_df: pd.DataFrame, next_gw: int,
                   horizon: int = DEFAULT_HORIZON) -> pd.Series:
    """
    Projected points per player over `horizon` gameweeks starting at `next_gw`:
    per-match rate x fixture difficulty multiplier per match x availability, summed.

    The rate is the mean of form (last 30 days) and points-per-game (season), which
    damps short hot streaks. FPL's ep_next is not used: in the live API it equals form
    for almost every player, so it carries no fixture information.
    Blanks score 0 and double gameweeks count both matches.

    Returns a Series indexed by player_id.
    """
    df = players_df.set_index("player_id")
    form = pd.to_numeric(df["form"], errors="coerce").fillna(0.0)
    ppg = pd.to_numeric(df["points_per_game"], errors="coerce").fillna(0.0)
    rate = (form + ppg) / 2

    total = pd.Series(0.0, index=df.index)
    for gw in range(next_gw, next_gw + horizon):
        availability_map = AVAILABILITY_NEXT_GW if gw == next_gw else AVAILABILITY_LATER
        availability = df["status"].map(availability_map).fillna(0.0)
        multipliers = _team_fixture_multipliers(fixtures_df, gw)
        total += rate * availability * df["team_id"].map(multipliers).fillna(0.0)
    return total.round(1)


# ------------------------------------------------------------------------------
# Free transfers
# ------------------------------------------------------------------------------

def estimate_free_transfers(history: Dict) -> int:
    """
    Free transfers available for the next deadline, replayed from the manager's public
    history (entry/{id}/history/). Rules since 2024/25: one more per gameweek, at most
    MAX_FREE_TRANSFERS banked; Wildcard and Free Hit weeks keep the count unchanged.
    One-off top-ups FPL sometimes grants (e.g. for AFCON) are not visible, so this is
    an estimate.
    """
    events = sorted(history.get("current", []), key=lambda e: e["event"])
    if not events:
        return 1
    chip_weeks = {c.get("event") for c in history.get("chips", []) if c.get("name") in ("wildcard", "freehit")}
    free = 1  # after the first gameweek played (its transfers are unlimited)
    for e in events[1:]:
        if e["event"] in chip_weeks:
            continue
        free = min(MAX_FREE_TRANSFERS, max(0, free - int(e.get("event_transfers", 0))) + 1)
    return free


# ------------------------------------------------------------------------------
# Recommendations
# ------------------------------------------------------------------------------

@dataclass
class TransferSuggestion:
    out_id: int
    out_name: str
    position: str
    out_sell: int  # tenths
    out_points: float
    in_id: int
    in_name: str
    in_team: str
    in_price: int  # tenths
    in_points: float
    bank_after: int  # tenths
    gain: float  # projected points the best starting XI gains, not in_points - out_points


def best_xi_points(squad: pd.DataFrame, projections: pd.Series) -> float:
    """Projected points of the squad's best legal starting XI (1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD)."""
    points = squad["player_id"].map(projections).fillna(0.0)
    ranked = {pos: sorted(points[squad["position"] == pos], reverse=True) for pos in ("GK", "DEF", "MID", "FWD")}
    best = 0.0
    for defs, mids, fwds in FORMATIONS:
        if len(ranked["DEF"]) < defs or len(ranked["MID"]) < mids or len(ranked["FWD"]) < fwds:
            continue
        best = max(best, sum(ranked["GK"][:1]) + sum(ranked["DEF"][:defs])
                   + sum(ranked["MID"][:mids]) + sum(ranked["FWD"][:fwds]))
    return round(best, 1)


def rank_transfers(squad: pd.DataFrame, players_df: pd.DataFrame, projections: pd.Series,
                   bank: int, team_names: Dict[int, str]) -> List[TransferSuggestion]:
    """
    The best single transfer per outgoing player, ranked by how much it raises the best
    starting XI's projection. Upgrading a player who would sit on the bench gains nothing.

    squad: player_id, name, team_id, position, selling_price (tenths)
    players_df: the full player pool (player_id, name, team_id, position, price, status)
    bank: money in the bank, in tenths
    Only transfers with a positive gain are returned.
    """
    pool = players_df.assign(
        price_tenths=players_df["price"].map(to_tenths),
        points=players_df["player_id"].map(projections).fillna(0.0),
    )
    pool = pool[(pool["status"] == "a") & (~pool["player_id"].isin(squad["player_id"]))]
    club_counts = squad["team_id"].value_counts()
    base = best_xi_points(squad, projections)

    suggestions = []
    for idx, out in squad.iterrows():
        budget = bank + int(out["selling_price"])
        counts_after_sale = club_counts.copy()
        counts_after_sale[out["team_id"]] -= 1
        candidates = pool[
            (pool["position"] == out["position"])
            & (pool["price_tenths"] <= budget)
            & (pool["team_id"].map(counts_after_sale).fillna(0) < MAX_PER_CLUB)
        ].nlargest(CANDIDATES_PER_PLAYER, "points")

        best, best_gain = None, 0.0
        for _, cand in candidates.iterrows():
            trial = squad.copy()
            trial.loc[idx, ["player_id", "position"]] = [cand["player_id"], cand["position"]]
            gain = round(best_xi_points(trial, projections) - base, 1)
            if gain > best_gain:
                best, best_gain = cand, gain
        if best is None:
            continue

        suggestions.append(TransferSuggestion(
            out_id=int(out["player_id"]), out_name=out["name"], position=out["position"],
            out_sell=int(out["selling_price"]), out_points=float(projections.get(out["player_id"], 0.0)),
            in_id=int(best["player_id"]), in_name=best["name"],
            in_team=team_names.get(int(best["team_id"]), "?"),
            in_price=int(best["price_tenths"]), in_points=float(best["points"]),
            bank_after=budget - int(best["price_tenths"]), gain=best_gain,
        ))

    suggestions.sort(key=lambda s: s.gain, reverse=True)
    return suggestions


def apply_transfer(squad: pd.DataFrame, move: TransferSuggestion, players_df: pd.DataFrame) -> pd.DataFrame:
    """The squad after `move`; the new player's selling price is what was paid."""
    new_team = int(players_df.loc[players_df["player_id"] == move.in_id, "team_id"].iloc[0])
    after = squad.copy()
    after.loc[after["player_id"] == move.out_id, ["player_id", "name", "team_id", "selling_price"]] = [
        move.in_id, move.in_name, new_team, move.in_price]
    return after


def plan_transfers(squad: pd.DataFrame, players_df: pd.DataFrame, projections: pd.Series, bank: int,
                   team_names: Dict[int, str], free_transfers: int,
                   min_gain: float = MIN_GAIN_PER_TRANSFER) -> Tuple[List[TransferSuggestion], pd.DataFrame]:
    """
    Use up to `free_transfers` moves, greedily taking the biggest XI gain each time and
    stopping when no move gains at least `min_gain` (better to bank the transfer).
    Never suggests a points hit. Returns (moves in order, squad after them).
    """
    moves = []
    for _ in range(max(free_transfers, 0)):
        ranked = rank_transfers(squad, players_df, projections, bank, team_names)
        if not ranked or ranked[0].gain < min_gain:
            break
        moves.append(ranked[0])
        squad, bank = apply_transfer(squad, ranked[0], players_df), ranked[0].bank_after
    return moves, squad


def suggest_captains(squad: pd.DataFrame, next_gw_points: pd.Series, top_n: int = 2) -> pd.DataFrame:
    """Squad players ranked by projected points for the next gameweek (project_points, horizon=1)."""
    ranked = squad.assign(next_gw_points=squad["player_id"].map(next_gw_points).fillna(0.0))
    return ranked.nlargest(top_n, "next_gw_points")[["player_id", "name", "position", "next_gw_points"]]


def _move_line(label: str, s: TransferSuggestion) -> str:
    return (f"{label} OUT {s.out_name} ({s.position}, sells {fmt_money(s.out_sell)}, {s.out_points:.1f} pts) "
            f"-> IN {s.in_name} ({s.position}, {s.in_team}, {fmt_money(s.in_price)}, {s.in_points:.1f} pts). "
            f"Starting XI gain +{s.gain:.1f} pts. Bank after: {fmt_money(s.bank_after)}.")


def format_recommendations(plan: List[TransferSuggestion], alternatives: List[TransferSuggestion],
                           captains: pd.DataFrame, bank: int, free_transfers: int, next_gw: int,
                           horizon: int = DEFAULT_HORIZON, prices_estimated: bool = False) -> str:
    """Render the computed recommendations as a prompt section the LLM must stick to."""
    lines = [
        f"Projected points cover GW{next_gw}-GW{next_gw + horizon - 1} "
        f"(average of form and points-per-game, scaled by fixture difficulty and availability). "
        f"Gains count only players in the best starting XI.",
        f"Bank: {fmt_money(bank)}. Free transfers: {free_transfers} (estimated from transfer history). "
        f"Each transfer beyond those costs 4 points; no hits are suggested.",
    ]
    if prices_estimated:
        lines.append("Some selling prices are estimates (purchase price unknown).")

    if not plan:
        lines.append("Transfer plan: no transfer gains enough. Recommend saving the free transfer.")
    elif len(plan) == 1:
        lines.append("Transfer plan (1 move):")
        lines.append(_move_line("1.", plan[0]))
    else:
        lines.append(f"Transfer plan ({len(plan)} moves, make all of them, in this order; "
                     f"each bank figure includes the moves before it):")
        lines.extend(_move_line(f"{i}.", s) for i, s in enumerate(plan, 1))
    if alternatives:
        lines.append("Alternatives to move 1 (instead of it, not in addition):")
        lines.extend(_move_line(f"Alt {chr(64 + i)}.", s) for i, s in enumerate(alternatives, 1))

    if not captains.empty:
        picks = [f"{r['name']} ({r['position']}, {r['next_gw_points']:.1f} projected pts in GW{next_gw})"
                 for _, r in captains.iterrows()]
        after = " (after the transfers)" if plan else ""
        lines.append(f"Captain{after}: {picks[0]}" + (f". Vice-captain: {picks[1]}" if len(picks) > 1 else "") + ".")

    return "\n".join(lines)


def _move_row(label: str, s: TransferSuggestion) -> str:
    return (f"| {label} | {s.out_name} ({s.position}, sells {fmt_money(s.out_sell)}) | "
            f"{s.in_name} ({s.position}, {s.in_team}) | {fmt_money(s.in_price)} | "
            f"{s.out_points:.1f} → {s.in_points:.1f} | +{s.gain:.1f} | {fmt_money(s.bank_after)} |")


def render_plan_markdown(plan: List[TransferSuggestion], alternatives: List[TransferSuggestion],
                         captains: pd.DataFrame, bank: int, free_transfers: int, next_gw: int,
                         horizon: int = DEFAULT_HORIZON, prices_estimated: bool = False) -> str:
    """
    The computed plan and captain as markdown, shown to the user above the model's answer.
    Every number the user acts on comes from here, so the model only has to explain it.
    """
    header = "| Move | Sell | Buy | Price | Projected pts (out → in) | XI gain | Bank after |\n|---|---|---|---|---|---|---|"
    lines = [f"### 📋 Computed plan for GW{next_gw}",
             f"*{free_transfers} free transfer{'s' if free_transfers != 1 else ''} (estimated), bank "
             f"{fmt_money(bank)}. Projected points cover GW{next_gw}–GW{next_gw + horizon - 1}; "
             f"XI gain counts only the best starting XI.*"]
    if prices_estimated:
        lines.append("*Some selling prices are estimates (purchase price unknown).*")
    if plan:
        lines += ["", header] + [_move_row(str(i), s) for i, s in enumerate(plan, 1)]
        if len(plan) > 1:
            lines.append("\n*Make all moves, in this order; each bank figure includes the moves before it.*")
    else:
        lines.append(f"\n**No transfer gains at least {MIN_GAIN_PER_TRANSFER:.1f} points: save the free transfer.**")
    if alternatives:
        lines += ["", "**Alternatives to move 1** (instead of it, not in addition):", "", header]
        lines += [_move_row(f"Alt {chr(64 + i)}", s) for i, s in enumerate(alternatives, 1)]
    if not captains.empty:
        picks = [f"**{r['name']}** ({r['position']}), {r['next_gw_points']:.1f} projected pts in GW{next_gw}"
                 for _, r in captains.iterrows()]
        after = " (after the transfers)" if plan else ""
        lines.append(f"\n**©️ Captain{after}:** {picks[0]}" + (f" · **Vice:** {picks[1]}" if len(picks) > 1 else ""))
    return "\n".join(lines)
