"""Run the multi-stop research pipeline or replay a frozen validation selection."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

from .scenario import generate, parse
from .selection import Selector
from .study import BANDS, replay, select


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(folder, package, result, data):
    """Publish a complete new directory at once. Never modify an old study."""
    if folder.exists():
        raise FileExistsError(f"Use a fresh output path: {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as scratch:
        stage = Path(scratch) / "results"
        stage.mkdir()
        files = {
            "scenario.json": data,
            "frozen.json": package,
            "summary.json": {k: result[k] for k in ("mean_saving_pct", "summary")},
            "runs.json": {"runs": result["runs"]},
            "bounds.json": result["certificates"],
        }
        for name, value in files.items():
            with (stage / name).open("x", encoding="utf-8") as out:
                json.dump(value, out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                out.write("\n")
        with (stage / "decisions.jsonl").open("x", encoding="utf-8") as out:
            for row in result["decisions"]:
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stage.rename(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="private scenario JSON (default: synthetic)")
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument("--groups", type=int, default=19)
    parser.add_argument("--days", type=int, default=12)
    parser.add_argument("--holdout", type=int, default=2, help="days for each of validation and test")
    parser.add_argument("--waves", type=int, default=2)
    parser.add_argument("--wait", type=int, nargs="+", metavar="MINUTES",
                        help="nonnegative waits (default: " + " ".join(map(str, BANDS)) + ")")
    parser.add_argument("--engine", choices=["python", "node"], default="python")
    parser.add_argument("--frozen", type=Path, help="reuse a previous frozen.json with its wait grid")
    parser.add_argument("--out", type=Path, help="new directory for the six local output files")
    args = parser.parse_args()
    if args.wait and (min(args.wait) < 0 or args.frozen):
        parser.error("Use nonnegative waits. A frozen run already includes its wait grid.")
    if args.out and args.out.exists():
        parser.error("Choose an output directory that does not exist yet")
    try:
        raw = read(args.input) if args.input else generate(
            args.seed, args.groups, args.days, args.waves, args.holdout)
        scenario = parse(raw)
        with Selector(args.engine) as solver:
            package = read(args.frozen) if args.frozen else select(scenario, args.wait or BANDS, solver)
            result = replay(scenario, package, solver)
        print("wait    direct    selected    saving   vehicles    3-stop    held   lower bound")
        for row in result["summary"]:
            print(f"{row['wait']:4} {row['comparisons']['direct']:9} {row['cost']:11} "
                  f"{row['saving_pct']:8.3f}% {row['vehicles']:10} {row['three_stops']:9} "
                  f"{row['held_stops']:7} {row['lower_bound']:13}")
        checks = sum(row["prefix_cut"] is not None for row in result["summary"])
        print(f"Mean saving: {result['mean_saving_pct']:.4f}% | trips verified | "
              f"nonempty prefix checks: {checks}/{len(result['summary'])}")
        if args.out:
            save(args.out, package, result, raw)
            print(f"Results: {args.out}")
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"Study failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
