"""
Automatic checks on one answer. Each returns a CheckResult, or nothing when the check
does not apply to the case. All checks compare against the exact context the model saw
or the answer computed in code, so no judge model is needed.
"""
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Set

from fpl_bot.utils import REASONING_MARKERS

from .cases import Case

ABSTAIN_PATTERN = re.compile(
    r"(do not|don't|does not|doesn't|cannot|can't) (have|contain|include|provide|find|answer)"
    r"|not (available|provided|included) in"
    r"|no (data|information) (on|about|for|available)",
    re.IGNORECASE)
# A decimal not inside a longer number or version string; a trailing full stop ends a sentence.
DECIMAL_PATTERN = re.compile(r"(?<!\d)(?<!\d\.)\d+\.\d+(?!\.?\d)")
# FPL's short team names and the full names models (correctly) use instead.
TEAM_ALIASES = {
    "Spurs": ["Tottenham"], "Man Utd": ["Manchester United", "Man United"],
    "Man City": ["Manchester City"], "Nott'm Forest": ["Nottingham Forest", "Nott'm Forest", "Forest"],
    "Wolves": ["Wolverhampton"], "Newcastle": ["Newcastle United"], "Brighton": ["Brighton & Hove Albion"],
}
WARNING_PREFIX = "⚠️ The model"
MIN_NAME_LENGTH = 4  # shorter web names (e.g. 'Ings') collide with ordinary words too often


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class Generation:
    answer: str
    finish_reason: Optional[str]
    tokens: int
    seconds: float
    seconds_to_answer: Optional[float]


def names_in(text: str, all_names: Iterable[str]) -> Set[str]:
    """Player names (case-sensitive, whole words; 'Lewis' does not match inside 'Lewis-Potter') in `text`."""
    return {n for n in all_names
            if len(n) >= MIN_NAME_LENGTH and re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", text)}


def _mentions(answer_lower: str, fact: str) -> bool:
    """`fact` (or a team's full-name alias) appears in the lower-cased answer."""
    return any(f.lower() in answer_lower for f in [fact, *TEAM_ALIASES.get(fact, [])])


def _captaincy_section(answer: str) -> str:
    moves = answer.lower().find("proposed moves")
    start = answer.lower().find("captain", max(moves, 0))
    return answer[start:start + 400] if start != -1 else answer


def _first_captain_named(section: str) -> str:
    """
    The pick the answer leads with: the first bold span that isn't a heading, else the
    opening text. A correct name mentioned later ("while you hold Wirtz...") doesn't count.
    """
    bold = [b for b in re.findall(r"\*\*(.+?)\*\*", section) if "captain" not in b.lower()]
    return bold[0] if bold else section[:150]


def run_checks(case: Case, gen: Generation, intent: str, context: str, all_names: Set[str],
               squad_names: Set[str], transfers: List, captains: List[str]) -> List[CheckResult]:
    answer = gen.answer
    lower = answer.lower()
    results = []

    leaked = [m for m in REASONING_MARKERS if m in answer]
    completed = (bool(answer.strip()) and not answer.startswith(WARNING_PREFIX) and not leaked
                 and gen.finish_reason != "length")
    detail = f"reasoning leaked ({', '.join(leaked)})" if leaked else f"finish={gen.finish_reason}"
    results.append(CheckResult("completed", completed, "" if completed else detail))

    if case.expected_intent:
        results.append(CheckResult("routed_correctly", intent == case.expected_intent,
                                   f"routed to {intent}" if intent != case.expected_intent else ""))

    ungrounded = sorted(names_in(answer, all_names) - names_in(context, all_names))
    results.append(CheckResult("grounded_names", not ungrounded, ", ".join(ungrounded)))

    numbers_context = set(DECIMAL_PATTERN.findall(context))
    invented = sorted(set(DECIMAL_PATTERN.findall(answer)) - numbers_context)
    results.append(CheckResult("grounded_numbers", not invented, ", ".join(invented)))

    if case.expect_all:
        missing = [e for e in case.expect_all if not _mentions(lower, e)]
        results.append(CheckResult("expected_facts", not missing, "missing: " + ", ".join(missing) if missing else ""))
    if case.expect_any:
        hit = any(_mentions(lower, e) for e in case.expect_any)
        results.append(CheckResult("expected_facts", hit, "" if hit else "none of: " + ", ".join(case.expect_any)))

    if case.kind == "abstain":
        abstained = bool(ABSTAIN_PATTERN.search(answer))
        results.append(CheckResult("abstains", abstained, "" if abstained else "answered instead of abstaining"))

    if case.kind == "advice" and intent == "player_advice":
        results.extend(_advice_checks(case.advice_focus or "transfers", answer, all_names, squad_names,
                                      transfers, captains))
    return results


def _advice_checks(focus: str, answer: str, all_names: Set[str], squad_names: Set[str], transfers: List,
                   captains: List[str]) -> List[CheckResult]:
    """
    focus 'transfers': full advice (best move, captain, all sections).
    focus 'sell': names the best player to sell. focus 'captain': names the computed captain.
    All foci: no recommended player outside the squad and the computed options.
    """
    lower = answer.lower()
    results = []

    if focus == "transfers" and transfers:
        top = transfers[0]
        ok = top.out_name in answer and top.in_name in answer
        results.append(CheckResult("top_transfer_presented", ok,
                                   "" if ok else f"missing {top.out_name} -> {top.in_name}"))
    elif focus == "transfers":
        ok = any(word in lower for word in ("roll", "save", "bank the"))
        results.append(CheckResult("top_transfer_presented", ok, "" if ok else "should recommend saving the transfer"))
    elif focus == "sell" and transfers:
        ok = transfers[0].out_name in answer
        results.append(CheckResult("top_sell_presented", ok, "" if ok else f"missing {transfers[0].out_name}"))

    allowed = squad_names | {t.in_name for t in transfers}
    allowed |= {n.split(".")[-1] for n in allowed if "." in n}  # 'B.Fernandes' is written 'Fernandes'
    invented = sorted(names_in(answer, all_names) - allowed)
    results.append(CheckResult("no_invented_targets", not invented, ", ".join(invented)))

    if captains and focus in ("transfers", "captain"):
        named = _first_captain_named(_captaincy_section(answer))
        ok = captains[0] in named
        results.append(CheckResult("captain_correct", ok,
                                   "" if ok else f"expected {captains[0]}, led with '{named[:40].strip()}'"))

    if focus == "transfers":
        missing = [s for s in ("weak links", "proposed moves", "captain") if s not in lower]
        results.append(CheckResult("has_sections", not missing, ", ".join(missing)))
    return results
