"""
Phase 3, gate 3: does an untrained LLM choose better than the optimiser, and does the news help it?

    uv run python -m research.experiments.chooser run news no_news --seasons 2023-24
    uv run python -m research.experiments.chooser report

Answers are saved as they arrive in data/research/answers/<model>/<variant>.jsonl. A rerun skips finished ones
and asks again if the question or the request settings have changed. The report ignores outdated answers.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

import pandas as pd

from research.dataset.repos import DATA_DIR
from research.llm import options
from research.llm.client import ChatClient
from research.llm.news import day_of
from research.llm.option_model import MIN_GAIN, deadlines
from research.llm.prompt import SAVE, VARIANTS, build

from .baselines import SEASONS, VALIDATION, interval
from .output import save_and_print

ANSWERS = DATA_DIR / "answers"
MAX_FAILURES_IN_A_ROW = 10  # then the API is down or misconfigured, so stop asking
PER_KIND = 10  # questions per gameweek from each kind of squad


def sample(seasons: List[str], per_kind: int) -> List[dict]:
    return [q for q in options.load("questions", seasons) if q["options"] and int(q["id"].rsplit("_", 1)[1]) < per_kind]


def read_answers(path) -> List[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def ask_all(ask, questions: List[dict], save, workers: int) -> int:
    """Ask every question and save each answer as it arrives. One failure doesn't stop the rest. Returns failures."""
    failures, in_a_row = 0, 0
    pool = ThreadPoolExecutor(workers)
    try:
        for finished in as_completed([pool.submit(ask, q) for q in questions]):
            try:
                save(finished.result())
                in_a_row = 0
            except Exception as e:
                failures, in_a_row = failures + 1, in_a_row + 1
                print(f"  failed: {e}", file=sys.stderr, flush=True)
                if in_a_row >= MAX_FAILURES_IN_A_ROW:
                    raise RuntimeError(f"{in_a_row} questions in a row failed; stopping") from e
    finally:
        pool.shutdown(cancel_futures=True)  # on an early stop or Ctrl-C, don't send the queued questions
    return failures


def run(variants: List[str], seasons: List[str], per_kind: int, workers: int) -> int:
    client, when, failures = ChatClient(), deadlines(), 0
    folder = ANSWERS / re.sub(r"[^\w.-]+", "_", client.model.replace("/", "__"))
    folder.mkdir(parents=True, exist_ok=True)
    questions = sample(seasons, per_kind)
    for name in variants:
        path, variant = folder / f"{name}.jsonl", VARIANTS[name]
        request = hashlib.sha256(json.dumps(client.settings(variant.reasoning), sort_keys=True).encode()).hexdigest()[:16]
        done = {(a["id"], a["prompt"], a["request"]) for a in read_answers(path)}
        prompts = {q["id"]: build(q, day_of(when[(q["season"], q["gw"])]), variant) for q in questions}
        todo = [q for q in questions if (q["id"], prompts[q["id"]].fingerprint, request) not in done]

        def ask(q):
            prompt = prompts[q["id"]]
            reply = client.choose(prompt.messages, prompt.letters, variant.reasoning)
            by_option = {prompt.letters[k]: round(v, 5) for k, v in reply.probabilities.items()}
            return {"id": q["id"], "prompt": prompt.fingerprint, "request": request, "choice": prompt.letters.get(reply.choice), "letter": reply.choice, "p": by_option,
                    "text": reply.text if variant.reasoning or reply.choice is None else "",
                    "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out}

        started = time.time()
        with path.open("a") as out:
            def save(answer):
                out.write(json.dumps(answer) + "\n")
                out.flush()
            failed = ask_all(ask, todo, save, workers)
        failures += failed
        print(f"{folder.name} {name}: {len(todo) - failed} new answers in {time.time() - started:.0f} s, {failed} failed", flush=True)
    return failures


def load_points() -> Dict[str, Dict[int, float]]:
    """Question -> option -> points over saving the transfer."""
    return {s["id"]: {SAVE: 0, **{i: p - s["save"] for i, p in enumerate(s["options"])}} for s in options.load("scores")}


def current_answers(path, questions: Dict[str, dict], when: Dict[tuple, str]) -> List[dict]:
    """The newest answer to each question as it is now; answers to earlier versions are left out."""
    kept = {}
    for a in read_answers(path):
        q = questions.get(a["id"])
        if q and build(q, day_of(when[(q["season"], q["gw"])]), VARIANTS[path.stem]).fingerprint == a["prompt"]:
            kept[a["id"]] = a
    return list(kept.values())


def answer_table(points: Dict[str, Dict[int, float]], first_pick: Dict[str, int], questions: List[dict]) -> pd.DataFrame:
    rows, by_id, when = [], {q["id"]: q for q in questions}, deadlines()
    for path in sorted(ANSWERS.glob("*/*.jsonl")):
        for a in current_answers(path, by_id, when):
            season, gw, kind, _ = a["id"].split("_")
            chosen, mine = a["choice"], points[a["id"]]
            valid = chosen is not None
            # An unreadable answer falls back to the optimiser, as it would in use.
            chosen = first_pick[a["id"]] if not valid else chosen
            rows.append({"model": path.parent.name, "variant": path.stem, "id": a["id"], "season": season, "gw": int(gw),
                         "squads": kind, "valid": valid, "same": chosen == first_pick[a["id"]], "save": chosen == SAVE,
                         "letter": a["letter"], "points": mine[chosen], "over_first": mine[chosen] - mine[first_pick[a["id"]]]})
    return pd.DataFrame(rows)


def _line(label: str, diff: pd.DataFrame) -> str:
    weekly = diff.groupby(["season", "gw"])["d"].mean()
    (a, b), (c, d) = interval(weekly), interval(weekly, 0.8)
    return f"  {label:<44}{weekly.mean():+6.2f}  95% [{a:+.2f}, {b:+.2f}]  80% [{c:+.2f}, {d:+.2f}]  ({len(diff)} questions)"


def report() -> None:
    questions = [q for q in options.load("questions") if q["options"]]
    first = {q["id"]: 0 if q["options"][0]["gain"] >= MIN_GAIN else SAVE for q in questions}
    selling_news = {q["id"] for q in questions if any(o["out"]["news"] for o in q["options"])}
    table = answer_table(load_points(), first, questions)
    lines = []
    for model, answers in table.groupby("model"):
        lines += ["", f"=== {model}"]
        usage = answers.groupby("variant").agg(questions=("id", "size"), readable=("valid", "mean"), same_as_first=("same", "mean"),
                                               saves=("save", "mean"), top_letter=("letter", lambda s: s.value_counts(normalize=True).max()))
        lines.append(usage.round(2).to_string())
        for title, keep in ((f"{VALIDATION} (gate)", answers["season"] == VALIDATION), ("all seasons answered", answers["season"] != "")):
            part = answers[keep]
            if part.empty:
                continue
            lines.append(f"\n{title}: points per decision over the optimiser's first pick")
            lines += [_line(v, g.assign(d=g["over_first"])) for v, g in part.groupby("variant")]
            wide = part.pivot(index=["id", "season", "gw", "squads"], columns="variant", values="points").reset_index()
            for other in ("no_news", "number_only", "shuffled_news", "real_names", "reasoning"):
                if "news" in wide and other in wide:
                    both = wide.dropna(subset=["news", other])
                    if len(both):
                        lines.append(_line(f"news minus {other}", both.assign(d=both["news"] - both[other])))
                        having = both[both["id"].isin(selling_news)]
                        lines.append(_line("   ...only questions with news", having.assign(d=having["news"] - having[other])))
    save_and_print("chooser.txt", "\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run")
    r.add_argument("variants", nargs="+", choices=list(VARIANTS))
    r.add_argument("--seasons", nargs="+", default=[VALIDATION], choices=SEASONS)
    r.add_argument("--per-kind", type=int, default=PER_KIND)
    r.add_argument("--workers", type=int, default=4)
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "run":
        sys.exit(1 if run(args.variants, args.seasons, args.per_kind, args.workers) else 0)
    else:
        report()


if __name__ == "__main__":
    main()
