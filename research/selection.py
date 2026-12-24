"""Select a maximum-gain set of simultaneous, station-disjoint departures."""
import json
import math
import os
import subprocess
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import List


# The state space is exponential in the number of connected loading docks.
# A single request can contain any number of independent components.
MAX_CONNECTED_STOPS = 24


def _components(candidates):
    """Separate independent station sets, preserving the order of offers."""
    offers = {}
    incident = {}
    for index, (stops, gain) in enumerate(candidates):
        if isinstance(stops, str) or len(stops) not in (2, 3) or len(set(stops)) != len(stops):
            raise ValueError("Each candidate needs two or three distinct loading stops")
        if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain):
            raise ValueError("Offer gain must be a finite number")
        if gain <= 0:
            continue
        offers[index] = (stops, Fraction(str(gain)))
        for stop in stops:
            incident.setdefault(stop, []).append(index)

    groups = []
    assigned = set()
    for start in offers:
        if start in assigned:
            continue
        pending = [start]
        assigned.add(start)
        visited = set()
        for index in pending:
            for stop in offers[index][0]:
                if stop in visited:
                    continue
                visited.add(stop)
                if len(visited) > MAX_CONNECTED_STOPS:
                    raise ValueError(f"More than {MAX_CONNECTED_STOPS} connected loading stops")
                for other in incident[stop]:
                    if other not in assigned:
                        pending.append(other)
                        assigned.add(other)

        # Use the same integer unit for every offer in a component. The text
        # representation protects large weights on their way to JS BigInt.
        scale = math.lcm(*(offers[i][1].denominator for i in pending))
        bits = {}
        rows = []
        for index in sorted(pending):
            stops, gain = offers[index]
            mask = 0
            for stop in stops:
                mask |= bits.setdefault(stop, 1 << len(bits))
            rows.append((index, mask, str(gain.numerator * (scale // gain.denominator))))
        groups.append(rows)
    return groups


def _solve(rows):
    incident = {}
    available = 0
    for index, mask, weight in rows:
        available |= mask
        remaining = mask
        while remaining:
            bit = remaining & -remaining
            incident.setdefault(bit, []).append((index, mask, int(weight)))
            remaining ^= bit

    @lru_cache(maxsize=None)
    def best(free):
        if not free:
            return 0, ()
        pivot = free & -free
        value, selection = 0, ()
        # The first offer at the earliest free station wins an exact tie.
        for index, mask, weight in incident[pivot]:
            if free & mask != mask:
                continue
            rest, taken = best(free ^ mask)
            if weight + rest > value:
                value = weight + rest
                selection = (index,) + taken
        skip = best(free ^ pivot)
        return skip if skip[0] > value else (value, selection)

    selected = best(available)[1]
    best.cache_clear()
    return selected


class Selector:
    """Pass ordered (loading_stops, gain) pairs. The shared destination is omitted.

    Use as a context manager to reuse one Node process across dispatch ticks.
    Both backends return indices into the original list in ascending order.
    """

    def __init__(self, engine="python"):
        if engine not in ("python", "node"):
            raise ValueError(f"Unknown selection engine: {engine}")
        self.engine = engine
        self._worker = None

    def __enter__(self):
        if self.engine == "node":
            if self._worker is not None:
                raise RuntimeError("Selector is already running")
            env = {k: v for k, v in os.environ.items() if k not in ("NODE_OPTIONS", "NODE_PATH")}
            self._worker = subprocess.Popen(
                ["node", str(Path(__file__).with_suffix(".cjs"))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8", bufsize=1, env=env,
            )
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        worker, self._worker = self._worker, None
        if worker is None:
            return
        try:
            worker.stdin.close()
        except BrokenPipeError:
            pass
        try:
            worker.wait(timeout=3)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()
        finally:
            worker.stdout.close()

    def _request(self, groups):
        try:
            self._worker.stdin.write(json.dumps(groups, separators=(",", ":")) + "\n")
            self._worker.stdin.flush()
            line = self._worker.stdout.readline()
        except BrokenPipeError as exc:
            raise RuntimeError("Node selector closed its pipe") from exc
        if not line:
            raise RuntimeError("Node selector terminated without a result")
        return json.loads(line)

    def choose(self, candidates) -> List[int]:
        groups = _components(candidates)
        if not groups:
            return []
        if self.engine == "python":
            return sorted(index for group in groups for index in _solve(group))
        if self._worker is None:
            with self:
                return self._request(groups)
        return self._request(groups)
