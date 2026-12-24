"""Counterfactual queue replay. All times in a projection are relative to 'now'."""
from bisect import bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass
from math import sqrt
from statistics import fmean, stdev


class History:
    """Prefix sums of arrivals that the live dispatcher has already seen."""

    def __init__(self):
        self.times = []
        self.totals = [0]

    def add(self, minute, boxes):
        if self.times and minute < self.times[-1]:
            raise ValueError("History must be chronological")
        if self.times and self.times[-1] == minute:
            self.totals[-1] += boxes
        else:
            self.times.append(minute)
            self.totals.append(self.totals[-1] + boxes)

    def volume(self, start, end):
        left = bisect_right(self.times, start)
        right = bisect_right(self.times, end)
        return self.totals[right] - self.totals[left]

    def segment(self, start, length):
        left = bisect_right(self.times, start)
        right = bisect_right(self.times, start + length)
        return [(self.times[i] - start, self.totals[i + 1] - self.totals[i])
                for i in range(left, right)]


def similar_windows(now, wait, horizon, histories):
    """Rank completed, paired windows by recent volume at both stations."""
    spans = (max(wait, 1), max(wait, 1) * 3)
    first = max(h.times[0] for h in histories)
    current = [(h, span, sqrt(h.volume(now - span, now)))
               for h in histories for span in spans]
    ranks = []
    # Bound work per quote even for a long-running dispatch.
    for lag in range(1, 25):
        start = now - lag * horizon
        if start - max(spans) < first:
            break
        distance = sum(abs(sqrt(h.volume(start - span, start)) - v) / (1 + v)
                       for h, span, v in current)
        ranks.append((distance, lag, start))
    return [start for _, _, start in sorted(ranks)[:8]]


@dataclass(frozen=True)
class Visit:
    eta: int
    room: int


@dataclass(frozen=True)
class Snapshot:
    stock: list
    history: History
    visits: list
    fare: int


@dataclass(frozen=True)
class Estimate:
    boxes: float
    mean_gain: float
    score: float
    samples: int


def project(stock, arrivals, capacity, wait, visits, candidate=None):
    """Return direct trips and candidate pickups for one possible future.

    Existing visits at equal ETA take precedence. A live detour has already
    been paid for, so only direct departures count against this station.
    """
    queue = deque(stock)
    volume = sum(qty for _, qty in stock)
    incoming = defaultdict(int)
    for minute, qty in arrivals:
        incoming[minute] += qty
    stops = defaultdict(list)
    for visit in visits:
        stops[visit.eta].append((visit.room, False))
    if candidate is not None:
        stops[candidate.eta].append((candidate.room, True))

    trips = picked = 0
    for minute in sorted(incoming.keys() | stops.keys()):
        # The queue following any event is smaller than one truckload.
        if queue and queue[0][0] + wait < minute:
            trips += 1
            queue.clear()
            volume = 0
        if incoming[minute]:
            queue.append((minute, incoming[minute]))
            volume += incoming[minute]
        full, volume = divmod(volume, capacity)
        trips += full
        removed = full * capacity
        for room, tagged in stops[minute]:
            received = min(room, volume)
            removed += received
            volume -= received
            if tagged:
                picked = received
        while removed:
            at, qty = queue.popleft()
            used = min(qty, removed)
            if qty > used:
                queue.appendleft((at, qty - used))
            removed -= used
        if queue and queue[0][0] + wait == minute:
            trips += 1
            queue.clear()
            volume = 0
    # Close the horizon identically in both alternatives.
    return trips + int(bool(queue)), picked


def estimate(now, source, stop, candidate, via_cost, capacity, wait, predict):
    """Compare waiting against leaving now, including both origin queues."""
    horizon = candidate.eta + 2 * wait
    starts = similar_windows(now, wait, horizon, (source.history, stop.history)) if predict else []
    if len(starts) < 4:
        starts = []
    gains, pickups = [], []
    for start in starts or [None]:
        a = source.history.segment(start, horizon) if start is not None else []
        b = stop.history.segment(start, horizon) if start is not None else []
        held, _ = project(source.stock, a, capacity, wait, source.visits)
        cleared, _ = project([], a, capacity, wait, source.visits)
        alone, _ = project(stop.stock, b, capacity, wait, stop.visits)
        shared, picked = project(stop.stock, b, capacity, wait, stop.visits, candidate)
        value = source.fare * (held - cleared) + stop.fare * (alone - shared)
        gains.append(value - via_cost)
        pickups.append(picked)
    mean = fmean(gains)
    penalty = stdev(gains) / sqrt(len(gains)) if len(gains) > 1 else 0.0
    return Estimate(fmean(pickups), mean, mean - penalty, len(starts))
