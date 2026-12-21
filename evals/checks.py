"""
Automatic checks on one answer. Each returns a CheckResult, or nothing when the check
does not apply to the case. All checks compare against the exact context the model saw
or the answer computed in code, so no judge model is needed.
"""
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set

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
# Answer split into claims: lines, and sentences (a full stop then a capital, bullet or bold).
SEGMENT_SPLIT = re.compile(r"\n+|(?<=[.!?])\s+(?=[A-Z*•\-])")
# Context split into per-player chunks: lines and '---'-separated documents.
CONTEXT_SPLIT = re.compile(r"\n|---")
# A sentence opening with a pronoun continues the previous sentence's subject.
PRONOUN_START = re.compile(r"^\W*(?:he|his|him|she|her|they|their|them)\b", re.IGNORECASE)
FORM_CLAIM = re.compile(r"\bform(?:\s+(?:of|is|at|was|rating))?[:\s]+(-?\d+(?:\.\d+)?)\b", re.IGNORECASE)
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
    """
    Player names (case-sensitive, whole words) in `text`: 'Lewis' does not match inside 'Lewis-Potter',
    nor 'Williams' inside 'B.Williams'.
    """
    return {n for n in all_names
            if len(n) >= MIN_NAME_LENGTH and re.search(rf"(?<![\w.-]){re.escape(n)}(?![\w-])", text)}


def name_variants(all_names: Iterable[str]) -> Dict[str, Set[str]]:
    """
    How a player may be written -> the FPL web names it can mean: 'B.Fernandes' is also 'Fernandes'.
    An exact web name means only that player; a short form shared by several players means all of them.
    """
    names = [n for n in all_names if len(n) >= MIN_NAME_LENGTH]
    variants: Dict[str, Set[str]] = {n: {n} for n in names}
    for n in names:
        short = n.split(".")[-1]
        if short != n and len(short) >= MIN_NAME_LENGTH and short not in names:
            variants.setdefault(short, set()).add(n)
    return variants


def _players_in(text: str, variants: Dict[str, Set[str]]) -> Set[str]:
    return set().union(*(variants[v] for v in names_in(text, variants)))


def misattributed_numbers(answer: str, context: str, all_names: Iterable[str]) -> List[str]:
    """
    Numbers the answer ties to a player that the context does not give for that player.

    For each claim (line or sentence) naming players, every decimal in it must appear in a
    context chunk about one of those players, and a 'form N' claim must equal a form value
    given for them. A claim opening with a pronoun ("His xG of ...") also counts the players
    of the claim before it in the same line. Catches right-number-wrong-player errors that grounded_numbers (any
    match anywhere in the context) lets through.
    """
    variants = name_variants(all_names)
    chunks: Dict[str, List[str]] = {}
    for chunk in CONTEXT_SPLIT.split(context):
        for player in _players_in(chunk, variants):
            chunks.setdefault(player, []).append(chunk)

    problems = []
    for line in answer.split("\n"):
        previous: Set[str] = set()
        for claim in SEGMENT_SPLIT.split(line):
            players = _players_in(claim, variants)
            if PRONOUN_START.match(claim):
                players |= previous
            previous = players or previous
            problems += _claim_problems(claim, players, chunks)
    return sorted(set(problems))


def _claim_problems(claim: str, players: Set[str], chunks: Dict[str, List[str]]) -> List[str]:
    problems: List[str] = []
    if players:
        pool = "\n".join(c for p in players for c in chunks.get(p, []))
        known = set(DECIMAL_PATTERN.findall(pool))
        who = "/".join(sorted(players))
        problems += [f"{n} ({who})" for n in DECIMAL_PATTERN.findall(claim) if n not in known]
        forms = {float(v) for v in FORM_CLAIM.findall(pool)}
        problems += [f"form {v} ({who})" for v in FORM_CLAIM.findall(claim)
                     if forms and float(v) not in forms and f"{v} ({who})" not in problems]
    return problems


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

    misattributed = misattributed_numbers(answer, context, all_names)
    results.append(CheckResult("numbers_attributed", not misattributed, ", ".join(misattributed)))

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
