"""Run a reproducible comparison and optionally export the complete audit trail."""
import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

from src.dispatch import POLICIES, simulate
from src.model import parse_problem, read_problem


def compare(problem, waits):
    for wait in waits:
        scenario = replace(problem, max_wait=wait)
        for policy in POLICIES:
            trips, decisions = simulate(scenario, policy)
            cost = sum(trip.cost for trip in trips)
            if policy == "direct":
                baseline = cost
            detours = [trip for trip in trips if trip.via is not None]
            misses = sum(not any(load.station == trip.via for load in trip.loads)
                         for trip in detours)
            summary = {
                "max_wait": wait,
                "policy": policy,
                "cost": cost,
                "trips": len(trips),
                "detours": len(detours),
                "empty_stops": misses,
                "saving_pct": round(100 * (baseline - cost) / baseline, 4) if baseline else None,
                "history_quotes": sum(d["samples"] > 0 for d in decisions),
            }
            yield summary, trips, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(Path(__file__).parent / "data" / "story.json"),
                        help="scenario JSON, or - for stdin (default: bundled story)")
    parser.add_argument("--wait", type=int, nargs="+", help="override maximum wait in minutes")
    parser.add_argument("--out", type=Path, help="write a new JSON file with trips and decisions")
    args = parser.parse_args()
    if args.wait and min(args.wait) < 0:
        parser.error("--wait must be non-negative")
    try:
        if args.input == "-":
            problem = parse_problem(json.loads(sys.stdin.read().removeprefix("\ufeff")))
        else:
            problem = read_problem(Path(args.input))
        waits = list(dict.fromkeys(args.wait or [problem.max_wait]))
        print("wait  policy       cost   trips   detours   empty   saving vs direct   history quotes")
        rows = []
        for summary, trips, decisions in compare(problem, waits):
            pct = summary["saving_pct"]
            saving = "n/a" if pct is None else f"{pct:.2f}%"
            print(f"{summary['max_wait']:4}  {summary['policy']:<9} {summary['cost']:7} "
                  f"{summary['trips']:7} {summary['detours']:9} {summary['empty_stops']:7} "
                  f"{saving:>18} {summary['history_quotes']:16}")
            if args.out:
                rows.append({"summary": summary, "trips": [asdict(t) for t in trips],
                             "decisions": decisions})
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation keeps a previous comparison safe on a retry.
            with args.out.open("x", encoding="utf-8") as output:
                json.dump(rows, output, indent=2, ensure_ascii=False, allow_nan=False)
                output.write("\n")
            print(f"Saved {args.out}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
