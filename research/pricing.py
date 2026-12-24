"""Quote whole-route costs, including freight left at every stop."""
from collections import deque
from dataclasses import dataclass
from math import sqrt
from statistics import fmean, stdev

from src.forecast import Visit, project


@dataclass(frozen=True)
class Path:
    stations: tuple
    offsets: tuple
    delays: tuple
    duration: int
    fare: int


def make_path(routes, stations, dest):
    """A load must be picked up and delivered inside its own time budget."""
    offsets = [0]
    fare = duration = 0
    for a, b in zip(stations, stations[1:] + (dest,)):
        leg = routes.get((a, b))
        if not leg:
            return None
        duration += leg.minutes
        fare += leg.cost
        offsets.append(duration)
    offsets.pop()
    delays = tuple(max(at, duration - routes[s, dest].minutes)
                   for s, at in zip(stations, offsets))
    return Path(stations, tuple(offsets), delays, duration, fare)


def first_loads(stock, capacity, downstream):
    """Branch at the FIFO cut that leaves room for each downstream prefix."""
    limit = min(stock, capacity)
    options = [limit]
    free = capacity
    for qty in downstream:
        free -= qty
        if 0 < free < limit and free not in options:
            options.append(free)
    return options


def short_windows(clock, first, wait, horizon, histories, period):
    # Original short-window ranker. The stock control keeps the warm-up gate.
    lags = {k * horizon for k in range(1, 9)} | {k * period for k in range(1, 8)}
    windows = (wait, 3 * wait)
    recent = [(h, span, sqrt(h.volume(clock - span, clock)))
              for h in histories for span in windows]
    ranks = []
    for lag in lags:
        start = clock - lag
        if start - max(windows) < first or start + horizon > clock:
            continue
        distance = sum(abs(x - sqrt(h.volume(start - span, start))) / (1 + x)
                       for h, span, x in recent)
        ranks.append((distance, lag, start))
    return [start for _, _, start in sorted(ranks)[:8]]


def short_project(initial, arrivals, cap, wait, horizon, pickup_time=None, room=0):
    """Short-policy FIFO simulation with a discounted terminal truck."""
    stock = deque(initial)
    total = sum(qty for _, qty in stock)
    trips = picked = index = 0
    while index < len(arrivals) or pickup_time is not None:
        event = arrivals[index][0] if index < len(arrivals) else horizon + 1
        tick = min(event, pickup_time) if pickup_time is not None else event
        if stock and stock[0][0] + wait < tick:
            trips += 1
            stock.clear()
            total = 0
        if event == tick:
            qty = arrivals[index][1]
            stock.append((tick, qty))
            total += qty
            index += 1
        full, total = divmod(total, cap)
        trips += full
        take = full * cap
        if tick == pickup_time:
            picked = min(room, total)
            take += picked
            total -= picked
            pickup_time = None
        while take:
            at, qty = stock.popleft()
            if qty > take:
                stock.appendleft((at, qty - take))
                break
            take -= qty
        if stock and stock[0][0] + wait <= tick:
            trips += 1
            stock.clear()
            total = 0
    if stock:
        trips += 1 if stock[0][0] + wait <= horizon else 0.5 + 0.5 * total / cap
    return trips, picked


def short_quote(now, first, wait, period, path, snapshots, caps, history=False):
    a, b = path.stations
    origin, stop = snapshots[a], snapshots[b]
    eta = path.offsets[1]
    horizon = eta + 4 * wait
    starts = short_windows(now, first, wait, horizon, (origin.history, stop.history), period)
    if len(starts) < 4:
        return None
    load = sum(qty for _, qty in origin.stock)
    gains, pickups = [], []
    for start in starts if history else [None]:
        left = origin.history.segment(start, horizon) if history else []
        right = stop.history.segment(start, horizon) if history else []
        held, _ = short_project(origin.stock, left, caps[a], wait, horizon)
        cleared, _ = short_project([], left, caps[a], wait, horizon)
        alone, _ = short_project(stop.stock, right, caps[b], wait, horizon)
        pooled, picked = short_project(stop.stock, right, caps[b], wait, horizon, eta, caps[a] - load)
        gains.append(origin.fare * (held - cleared) + stop.fare * (alone - pooled) - path.fare)
        pickups.append(picked)
    return summarize(gains, [load, fmean(pickups)], len(starts) if history else 0)


def summarize(gains, pickups, samples):
    mean = fmean(gains)
    error = stdev(gains) / sqrt(len(gains)) if len(gains) > 1 else 0.0
    return dict(mean_gain=mean, standard_error=error, score=mean - error,
                predicted=list(pickups), samples=samples)


def after_loading(stock, room):
    """The truck at the dock is ahead of every still pending same-minute visit."""
    rest = []
    picked = 0
    for at, boxes in stock:
        use = min(room - picked, boxes)
        picked += use
        if use < boxes:
            rest.append((at, boxes - use))
    return rest, picked


def route_quote(path, snapshots, caps, wait, scenes, first_load, *, onboard=None):
    """Reprice both queues under identical arrivals. A sunk leg is never charged twice.

    For a continuation, onboard is the free space before loading at the
    intermediate station. Finishing directly would fill that space first.
    """
    start = path.stations[0]
    gains = []
    takes = [[] for _ in path.stations]
    remaining_costs = []
    for sample in scenes or [{}]:
        room = caps[start] if onboard is None else onboard
        residual = 0
        baseline = snapshots[start].fare if onboard is not None else 0
        for i, station in enumerate(path.stations):
            state = snapshots[station]
            arrivals = sample.get(station, ())
            args = arrivals, caps[station], wait, state.visits
            if i == 0:
                direct, _ = after_loading(state.stock, onboard or 0)
                via, picked = after_loading(state.stock, first_load)
                alone, _ = project(direct, *args)
                shared, _ = project(via, *args)
            else:
                alone, _ = project(state.stock, *args)
                shared, picked = project(state.stock, *args, Visit(path.offsets[i], room))
            room -= picked
            takes[i].append(picked)
            residual += state.fare * shared
            baseline += state.fare * alone
        gains.append(baseline - residual - path.fare)
        remaining_costs.append(residual)
    quote = summarize(gains, [fmean(t) for t in takes], len(scenes))
    quote.update(residual_cost=fmean(remaining_costs), route_cost=path.fare)
    return quote
