"""
Run the eval cases against one model on a frozen snapshot.

    python -m evals.run --snapshot evals/snapshots/gw15
    python -m evals.run --snapshot evals/snapshots/gw15 --model mlx-community/Qwen3.5-9B-4bit --repeats 3

Each case goes through the app's real prompt pipeline (routing, computed
recommendations, retrieval, chat template), so the score reflects the whole system.
The checks score the model's text only; the code-rendered plan shown above it in the
app is saved alongside as `rendered_plan`.
Results are written to evals/results/ for `python -m evals.report`.

After changing the checks, re-score saved answers without regenerating them:

    python -m evals.run --rescore evals/results/gw15__*.json
"""
import argparse
import json
import sqlite3
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from fpl_bot import config, utils

from . import checks, report
from .cases import build_cases
from .snapshot import SNAPSHOT_ROOT, load_snapshot

RESULTS_ROOT = Path(config.PROJECT_ROOT) / "evals" / "results"


def generate(model_service, prompt_str: str) -> checks.Generation:
    """Run the model, keeping only the visible answer (reasoning stripped) plus timings."""
    reasoning_filter = utils.ReasoningStreamFilter(prompt_str)
    answer, finish_reason, tokens = "", None, 0
    start, seconds_to_answer = time.perf_counter(), None

    for response in model_service.generate_stream(prompt_str):
        tokens, finish_reason = response.generation_tokens, response.finish_reason
        visible = reasoning_filter.feed(response.text)
        if visible:
            answer = visible
            if seconds_to_answer is None:
                seconds_to_answer = time.perf_counter() - start

    return checks.Generation(answer=answer, finish_reason=finish_reason, tokens=tokens,
                             seconds=time.perf_counter() - start, seconds_to_answer=seconds_to_answer)


def run_eval(snapshot_dir: str, model_name: Optional[str] = None, repeats: int = 1,
             case_filter: Optional[str] = None, thinking: Optional[bool] = None,
             max_tokens: Optional[int] = None) -> Dict[str, Any]:
    snap = load_snapshot(snapshot_dir)  # must precede service creation: repoints config paths
    if model_name:
        config.MODEL_NAME = model_name
    if max_tokens:
        config.MAX_NEW_TOKENS = max_tokens
    if thinking is not None:
        config.ENABLE_THINKING = thinking

    from fpl_bot import assistant  # after config is repointed

    faiss_service = assistant.FAISSService.get_instance()
    model_service = assistant.ModelService.get_instance()

    with sqlite3.connect(config.DB_NAME) as conn:
        all_names = {row[0] for row in conn.execute("SELECT name FROM players")}
    squad_names = {p["name"] for p in snap.user_team["player_data"]}

    cases = [c for c in build_cases(snap) if not case_filter or case_filter in c.id]
    runs = []
    for case in cases:
        bundle = assistant.build_prompt(case.question, [], "Balanced", snap.user_team, snap.user_team_list,
                                            snap.user_context, snap.next_gw, faiss_service)
        prompt_str = model_service.render_prompt(bundle.messages)
        context = "\n".join(m["content"] for m in bundle.messages)

        for repeat in range(1, repeats + 1):
            gen = generate(model_service, prompt_str)
            results = checks.run_checks(case, gen, bundle.intent, context, all_names, squad_names,
                                        bundle.transfers, bundle.captains)
            mark = "✓" if all(r.passed for r in results) else "✗"
            print(f"{mark} {case.id} #{repeat}: {gen.seconds:.1f}s, {gen.tokens} tokens")
            runs.append({
                "case_id": case.id, "repeat": repeat, "question": case.question, "kind": case.kind,
                "intent": bundle.intent, "answer": gen.answer, "rendered_plan": bundle.rendered_plan,
                "finish_reason": gen.finish_reason,
                "tokens": gen.tokens, "seconds": round(gen.seconds, 2),
                "seconds_to_answer": None if gen.seconds_to_answer is None else round(gen.seconds_to_answer, 2),
                "checks": [asdict(r) for r in results],
            })

    return {
        "model": (config.MODEL_NAME + ("" if config.ENABLE_THINKING is not False else " (no thinking)")
                  + (f" ({max_tokens} tok)" if max_tokens else "")),
        "snapshot": Path(snapshot_dir).name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {"max_new_tokens": config.MAX_NEW_TOKENS, "temperature": config.TEMPERATURE,
                     "top_p": config.TOP_P, "repeats": repeats, "enable_thinking": config.ENABLE_THINKING},
        "runs": runs,
    }


def rescore(result_path: Path) -> Dict[str, Any]:
    """Re-run the checks on a result file's saved answers (no model needed) and save it."""
    results = json.loads(result_path.read_text())
    snap = load_snapshot(str(SNAPSHOT_ROOT / results["snapshot"]))
    from fpl_bot import assistant

    assistant.FAISSService._instance = None  # files may come from different snapshots: reload the index
    faiss_service = assistant.FAISSService.get_instance()
    with sqlite3.connect(config.DB_NAME) as conn:
        all_names = {row[0] for row in conn.execute("SELECT name FROM players")}
    squad_names = {p["name"] for p in snap.user_team["player_data"]}
    cases = {c.id: c for c in build_cases(snap)}

    bundles = {}
    for run in results["runs"]:
        case = cases.get(run["case_id"])
        if case is None:
            continue  # case no longer generated by this snapshot; keep old scores
        if case.id not in bundles:
            bundles[case.id] = assistant.build_prompt(
                case.question, [], "Balanced", snap.user_team, snap.user_team_list, snap.user_context,
                snap.next_gw, faiss_service)
        bundle = bundles[case.id]
        gen = checks.Generation(answer=run["answer"], finish_reason=run["finish_reason"], tokens=run["tokens"],
                                seconds=run["seconds"], seconds_to_answer=run["seconds_to_answer"])
        context = "\n".join(m["content"] for m in bundle.messages)
        run["checks"] = [asdict(r) for r in checks.run_checks(case, gen, bundle.intent, context, all_names,
                                                              squad_names, bundle.transfers, bundle.captains)]

    results["rescored_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", help="Snapshot directory (see evals.snapshot)")
    parser.add_argument("--rescore", nargs="+", type=Path, metavar="RESULT_JSON",
                        help="Re-check saved answers with the current checks instead of generating")
    parser.add_argument("--model", help=f"MLX model to evaluate (default: {config.MODEL_NAME})")
    parser.add_argument("--repeats", type=int, default=1, help="Runs per case; sampling varies, 3+ is steadier")
    parser.add_argument("--cases", help="Only run cases whose id contains this text")
    parser.add_argument("--no-thinking", action="store_true",
                        help="Switch reasoning off via the chat template (hybrid models like Qwen3.x)")
    parser.add_argument("--max-tokens", type=int,
                        help=f"Generation budget incl. reasoning (default: {config.MAX_NEW_TOKENS})")
    args = parser.parse_args()

    if args.rescore:
        summaries = [report.summarize(rescore(path)) for path in args.rescore]
        report.print_comparison(summaries)
        return
    if not args.snapshot:
        parser.error("--snapshot is required unless --rescore is given")

    results = run_eval(args.snapshot, args.model, args.repeats, args.cases,
                       thinking=False if args.no_thinking else None, max_tokens=args.max_tokens)

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = (results["model"].split("/")[-1].replace(" (no thinking)", "-nothink")
            .replace(f" ({args.max_tokens} tok)", f"-{args.max_tokens}tok"))
    out = RESULTS_ROOT / f"{results['snapshot']}__{slug}__{stamp}.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    report.print_comparison([report.summarize(results)])
    report.print_failures(results)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
