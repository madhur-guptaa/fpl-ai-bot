"""
Deterministic transfer and captaincy recommendations.

The LLM explains these numbers; it does not choose them. Every transfer suggested
here is legal: same position, affordable from bank + selling price, and within the
3-players-per-club limit. Money is handled in integer tenths (£0.1m units) to avoid
floating-point surprises at budget boundaries.
"""
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

MAX_PER_CLUB = 3
DEFAULT_HORIZON = 3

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

    @property
    def gain(self) -> float:
        return round(self.in_points - self.out_points, 1)


def suggest_transfers(squad: pd.DataFrame, players_df: pd.DataFrame, projections: pd.Series,
                      bank: int, team_names: Dict[int, str], top_n: int = 3) -> List[TransferSuggestion]:
    """
    Best single transfer for each squad player, ranked by projected points gained.

    squad: player_id, name, team_id, position, selling_price (tenths)
    players_df: the full player pool (player_id, name, team_id, position, price, status)
    bank: money in the bank, in tenths
    Only transfers with a positive gain are returned, at most one per outgoing player.
    """
    pool = players_df.assign(
        price_tenths=players_df["price"].map(to_tenths),
        points=players_df["player_id"].map(projections).fillna(0.0),
    )
    pool = pool[(pool["status"] == "a") & (~pool["player_id"].isin(squad["player_id"]))]
    club_counts = squad["team_id"].value_counts()

    suggestions = []
    for _, out in squad.iterrows():
        budget = bank + int(out["selling_price"])
        counts_after_sale = club_counts.copy()
        counts_after_sale[out["team_id"]] -= 1

        candidates = pool[
            (pool["position"] == out["position"])
            & (pool["price_tenths"] <= budget)
            & (pool["team_id"].map(counts_after_sale).fillna(0) < MAX_PER_CLUB)
        ]
        if candidates.empty:
            continue

        best = candidates.loc[candidates["points"].idxmax()]
        out_points = float(projections.get(out["player_id"], 0.0))
        if best["points"] <= out_points:
            continue

        suggestions.append(TransferSuggestion(
            out_id=int(out["player_id"]), out_name=out["name"], position=out["position"],
            out_sell=int(out["selling_price"]), out_points=out_points,
            in_id=int(best["player_id"]), in_name=best["name"],
            in_team=team_names.get(int(best["team_id"]), "?"),
            in_price=int(best["price_tenths"]), in_points=float(best["points"]),
            bank_after=budget - int(best["price_tenths"]),
        ))

    suggestions.sort(key=lambda s: s.gain, reverse=True)
    return suggestions[:top_n]


def suggest_captains(squad: pd.DataFrame, next_gw_points: pd.Series, top_n: int = 2) -> pd.DataFrame:
    """Squad players ranked by projected points for the next gameweek (project_points, horizon=1)."""
    ranked = squad.assign(next_gw_points=squad["player_id"].map(next_gw_points).fillna(0.0))
    return ranked.nlargest(top_n, "next_gw_points")[["player_id", "name", "position", "next_gw_points"]]


def format_recommendations(suggestions: List[TransferSuggestion], captains: pd.DataFrame, bank: int,
                           next_gw: int, horizon: int = DEFAULT_HORIZON,
                           prices_estimated: bool = False) -> str:
    """Render the computed recommendations as a prompt section the LLM must stick to."""
    lines = [
        f"Projected points cover GW{next_gw}-GW{next_gw + horizon - 1} "
        f"(average of form and points-per-game, scaled by fixture difficulty and availability).",
        f"Bank: {fmt_money(bank)}. Assumes one free transfer; each extra transfer costs 4 points.",
    ]
    if prices_estimated:
        lines.append("Some selling prices are estimates (purchase price unknown).")

    lines.append("Transfer options (alternatives, best first; each assumes it is the only transfer):")
    if suggestions:
        for i, s in enumerate(suggestions, 1):
            lines.append(
                f"{i}. OUT {s.out_name} ({s.position}, sells {fmt_money(s.out_sell)}, {s.out_points:.1f} pts) "
                f"-> IN {s.in_name} ({s.position}, {s.in_team}, {fmt_money(s.in_price)}, {s.in_points:.1f} pts). "
                f"Gain +{s.gain:.1f} pts. Bank after: {fmt_money(s.bank_after)}."
            )
    else:
        lines.append("No affordable transfer improves the projected points. Recommend rolling the transfer.")

    if not captains.empty:
        picks = [f"{r['name']} ({r['position']}, {r['next_gw_points']:.1f} projected pts in GW{next_gw})"
                 for _, r in captains.iterrows()]
        lines.append(f"Captain: {picks[0]}" + (f". Vice-captain: {picks[1]}" if len(picks) > 1 else "") + ".")

    return "\n".join(lines)
