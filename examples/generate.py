"""Generate invented, periodic orders on the story network. Write JSON to stdout."""
import argparse
import json
import random
from pathlib import Path


def generate(cycles=36, seed=19):
    rng = random.Random(seed)
    base = Path(__file__).resolve().parents[1] / "data" / "story.json"
    scenario = json.loads(base.read_text(encoding="utf-8"))
    orders = []

    def release(minute, origin, cargo, boxes):
        orders.append(dict(id=f"lot-{len(orders) + 1}", minute=minute, origin=origin,
                           destination="H", cargo=cargo, boxes=boxes))

    for cycle in range(cycles):
        # A regular late wave makes leaving early expensive on this lane.
        start = cycle * 72
        release(start, "A", "prints", rng.randint(5, 7))
        release(start + 8, "C", "prints", rng.randint(5, 8))
        if rng.random() < 0.8:
            release(start + rng.randint(26, 29), "A", "prints", rng.randint(6, 8))

        # A second, independent cargo class has competing inbound vehicles.
        release(start + 10, "B", "books", rng.randint(4, 9))
        release(start + 15, "A", "books", rng.randint(4, 8))
        release(start + 24, "C", "books", rng.randint(4, 10))
        if rng.random() < 0.35:
            release(start + 44, "C", "books", rng.randint(1, 6))

    scenario["orders"] = sorted(orders, key=lambda order: order["minute"])
    return scenario


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=36)
    parser.add_argument("--seed", type=int, default=19)
    options = parser.parse_args()
    if options.cycles < 1:
        parser.error("--cycles must be positive")
    print(json.dumps(generate(options.cycles, options.seed), indent=2))
