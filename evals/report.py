"""
Summarize and compare eval result files.

    python -m evals.report evals/results/*.json
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from rich.console import Console
from rich.table import Table

CHECK_ORDER = ["completed", "routed_correctly", "grounded_names", "grounded_numbers", "numbers_attributed",
               "expected_facts",
               "abstains", "top_transfer_presented", "top_sell_presented", "no_invented_targets", "captain_correct", "has_sections"]


def summarize(results: Dict[str, Any]) -> Dict[str, Any]:
    runs = results["runs"]
    per_check = defaultdict(lambda: [0, 0])
    for run in runs:
        for check in run["checks"]:
            per_check[check["name"]][0] += check["passed"]
            per_check[check["name"]][1] += 1

    answer_times = [r["seconds_to_answer"] for r in runs if r["seconds_to_answer"] is not None]
    return {
        "model": results["model"],
        "snapshot": results["snapshot"],
        "runs": len(runs),
        "all_checks_passed": sum(all(c["passed"] for c in r["checks"]) for r in runs) / max(len(runs), 1),
        "checks": {name: passed / total for name, (passed, total) in per_check.items()},
        "median_seconds": statistics.median(r["seconds"] for r in runs) if runs else 0.0,
        "median_seconds_to_answer": statistics.median(answer_times) if answer_times else None,
        "tokens_per_second": (sum(r["tokens"] for r in runs) / max(sum(r["seconds"] for r in runs), 1e-9)),
    }


def print_comparison(summaries: List[Dict[str, Any]], console: Console = None) -> None:
    console = console or Console()
    table = Table(title="FPL assistant eval", show_lines=False)
    table.add_column("metric")
    for s in summaries:
        table.add_column(s["model"].split("/")[-1], justify="right")

    pct = lambda v: "-" if v is None else f"{v:.0%}"
    table.add_row("[bold]all checks passed[/bold]", *[f"[bold]{pct(s['all_checks_passed'])}[/bold]" for s in summaries])
    names = [n for n in CHECK_ORDER if any(n in s["checks"] for s in summaries)]
    for name in names:
        table.add_row(name, *[pct(s["checks"].get(name)) for s in summaries])
    table.add_row("median seconds / answer", *[f"{s['median_seconds']:.1f}" for s in summaries])
    table.add_row("median seconds to first answer text",
                  *["-" if s["median_seconds_to_answer"] is None else f"{s['median_seconds_to_answer']:.1f}"
                    for s in summaries])
    table.add_row("tokens / second", *[f"{s['tokens_per_second']:.1f}" for s in summaries])
    table.add_row("runs", *[str(s["runs"]) for s in summaries])
    console.print(table)


def print_failures(results: Dict[str, Any], console: Console = None) -> None:
    console = console or Console()
    for run in results["runs"]:
        failed = [c for c in run["checks"] if not c["passed"]]
        if failed:
            details = "; ".join(f"{c['name']}" + (f" ({c['detail']})" if c["detail"] else "") for c in failed)
            console.print(f"[red]✗[/red] {run['case_id']} #{run['repeat']}: {details}")


def main():
    parser = argparse.ArgumentParser(description="Compare eval result files side by side.")
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--failures", action="store_true", help="also list failed checks per run")
    args = parser.parse_args()

    loaded = [json.loads(f.read_text()) for f in args.files]
    snapshots = {r["snapshot"] for r in loaded}
    if len(snapshots) > 1:
        Console().print(f"[yellow]⚠️ Results come from different snapshots {sorted(snapshots)}: "
                        f"scores are not directly comparable.[/yellow]")
    print_comparison([summarize(r) for r in loaded])
    if args.failures:
        for r in loaded:
            Console().print(f"\n[bold]{r['model']}[/bold]")
            print_failures(r)


if __name__ == "__main__":
    main()
