"""Frozen paired arrival scenarios and an optional completion-to-staging signal.

The only fitted state is the return value of fit().  Times are absolute
minutes on a common clock.  The model is plain JSON, including its cutoff.
"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from math import cos, log1p, sin, tau
from statistics import median_low


def _series(counts):
    times = sorted(counts)
    totals = [0]
    for t in times:
        totals.append(totals[-1] + counts[t])
    return {"times": times, "totals": totals}


def _volume(series, start, end):
    times, totals = series["times"], series["totals"]
    return totals[bisect_right(times, end)] - totals[bisect_right(times, start)]


def _slice(series, start, horizon):
    times, totals = series["times"], series["totals"]
    left = bisect_right(times, start)
    right = bisect_right(times, start + horizon)
    return [(times[i] - start, totals[i + 1] - totals[i]) for i in range(left, right)]


def _delay(completions, arrivals, cutoff, period):
    """Match daily volume quantiles when the two streams lack a shared ID.

    The nearest earlier completion is often from a different destination.
    Instead, match each staged batch's volume midpoint to the same percentile
    of all completed boxes in the period. Only use completed training periods.
    """
    gaps = []
    for index, minute in enumerate(arrivals["times"]):
        if minute >= cutoff:
            break
        start = minute // period * period
        end = start + period - 1
        completed = _volume(completions, start - 1, end)
        if not completed:
            continue
        staged = _volume(arrivals, start - 1, end)
        quantity = arrivals["totals"][index + 1] - arrivals["totals"][index]
        midpoint = _volume(arrivals, start - 1, minute) - quantity / 2
        offset = bisect_right(completions["times"], start - 1)
        target = completions["totals"][offset] + completed * midpoint / staged
        i = bisect_left(completions["totals"], target)
        gap = minute - completions["times"][i - 1]
        if 0 < gap <= period // 2:
            gaps.append(gap)
    return median_low(gaps) if len(gaps) >= 3 else None


def _features(minute, period, lag, recent, pending):
    angle = tau * (minute % period) / period
    return [1, sin(angle), cos(angle), log1p(recent(lag)),
            log1p(recent(3 * lag) - recent(lag)), pending]


def _ridge(rows, width):
    """Small normal equation with scale-relative penalty, intercept unpenalized."""
    matrix = [[0.0] * (width + 1) for _ in range(width)]
    for features, target in rows:
        for i in range(width):
            row = matrix[i]
            for j in range(width):
                row[j] += features[i] * features[j]
            row[-1] += features[i] * target
    for i in range(1, width):
        variance = matrix[i][i] - matrix[0][i] ** 2 / len(rows)
        matrix[i][i] += max(1e-6, 0.05 * variance)
    for i in range(width):
        pivot = max(range(i, width), key=lambda k: abs(matrix[k][i]))
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        scale = matrix[i][i]
        matrix[i] = [x / scale for x in matrix[i]]
        for j in range(width):
            if i != j:
                factor = matrix[j][i]
                matrix[j] = [x - factor * y for x, y in zip(matrix[j], matrix[i])]
    return [row[-1] for row in matrix]


def _predict(beta, x):
    return max(0.0, sum(a * b for a, b in zip(beta, x)))


def _calibrate(flow, completions, period, split, through, lag, share):
    """Compare a completion-aware forecast with a staging-only time model.

    Sample at completion, on entering the prediction window, and after the
    transfer delay. No training target may reach across the validation split.
    """
    candidates = {}
    for span in sorted({max(1, lag // 2), lag}):
        times = {t + offset for t in completions["times"] for offset in (0, lag - span, lag)}
        train, validation = [], []
        for t in sorted(times):
            if t + span > through or t < split <= t + span:
                continue
            pending = share * _volume(completions, t - lag, t - lag + span)
            recent = lambda width: _volume(flow, t - width, t)
            x = _features(t, period, lag, recent, pending)
            target = _volume(flow, t, t + span)
            if t < split:
                train.append((x, target))
            else:
                validation.append((t, x, target))
        if len(train) < 4 or not validation:
            continue
        width = len(train[0][0])
        base = _ridge(train, width - 1)
        full = _ridge(train, width)
        improvements = Counter()
        error = 0.0
        for t, x, target in validation:
            if x[-1] <= 0:
                continue
            loss = abs(_predict(base, x) - target)
            error += loss
            improvements[t // period] += loss - abs(_predict(full, x) - target)
        gain = sum(improvements.values())
        wins = sum(value > 0 for value in improvements.values())
        if gain <= 0 or wins * 2 <= len(improvements):
            continue
        train.extend((x, target) for _, x, target in validation)
        candidates[str(span)] = {"beta": _ridge(train, width),
                                 "weight": min(1.0, gain / error), "wins": wins}
    return candidates


def fit(orders, signals, period=1440):
    """Learn lane flows, destination mix and lead times on a training prefix."""
    if type(period) is not int or period < 1:
        raise ValueError("period must be a positive integer")
    lanes = defaultdict(Counter)
    by_station = defaultdict(Counter)
    completed = defaultdict(Counter)
    for order in orders:
        station = order.cargo, order.origin
        by_station[station][order.minute] += order.boxes
        lanes[station, order.destination][order.minute] += order.boxes
    for row in signals:
        completed[row["cargo"], row["origin"]][row["minute"]] += row["boxes"]

    times = [t for stream in (by_station, completed) for counts in stream.values() for t in counts]
    first = min(times, default=0) // period * period
    through = max(times, default=-1)
    cycles = (through - first) // period + 1
    split = first + (2 * cycles // 3) * period
    model = {"period": period, "first": first, "through": through, "lanes": {}}
    for ((cargo, origin), dest), counts in sorted(lanes.items()):
        lane = _series(counts)
        model["lanes"].setdefault(cargo, {}).setdefault(origin, {})[dest] = lane
        if cycles < 3 or not completed[cargo, origin]:
            continue
        station = _series(by_station[cargo, origin])
        upstream = _series(completed[cargo, origin])
        lag = _delay(upstream, station, split, period)
        total = _volume(station, first - 1, split - 1)
        if lag is None or not total:
            continue
        share = _volume(lane, first - 1, split - 1) / total
        if share:
            models = _calibrate(lane, upstream, period, split, through, lag, share)
            lane.update(lag=lag, share=share, models=models)
    return model


def _adjust(lane, samples, origin, history, now, horizon, period, pending):
    """Replace part of the near-term mass rather than counting signals twice."""
    if not pending or not lane.get("models"):
        return
    spans = [int(h) for h in lane["models"] if int(h) <= horizon]
    if not spans:
        return
    span = max(spans)
    predictor = lane["models"][str(span)]
    lag = lane["lag"]
    expected = [(t + lag - now, qty) for t, qty in sorted(pending.items())
                if 0 < t + lag - now <= span]
    total = sum(qty for _, qty in expected)
    if total == 0:
        return
    recent = lambda width: history.volume(now - width, now) if history else 0
    x = _features(now, period, lag, recent, lane["share"] * total)
    target = _predict(predictor["beta"], x)
    weight = predictor["weight"]
    for sample in samples:
        revised = Counter()
        for offset, qty in sample[origin]:
            revised[offset] += qty * (1 - weight) if offset <= span else qty
        for offset, qty in expected:
            revised[offset] += target * weight * qty / total
        sample[origin] = [(dt, round(q)) for dt, q in sorted(revised.items()) if round(q) > 0]


def scenarios(model, origins, destination, cargo, now, horizon, history, signals, *, upstream=True):
    """Replay at most eight same-phase windows, sharing one anchor across docks."""
    if not model or horizon <= 0 or now < model["through"]:
        return []
    period = model["period"]
    group = model["lanes"].get(cargo, {})
    lanes = {o: group.get(o, {}).get(destination) for o in origins}
    if not lanes or not all(lanes.values()):
        return []
    spans = {max(1, horizon // 2), horizon}
    observed = [(lane, width, log1p(history[o].volume(now - width, now)))
                for o, lane in lanes.items() if o in history for width in spans]
    last = model["through"] - horizon
    last -= (last - now) % period
    ranked = []
    for start in range(last, model["first"] - 1, -period):
        distance = sum(abs(log1p(_volume(lane, start - width, start)) - actual)
                       for lane, width, actual in observed)
        ranked.append((distance, -start))
    if len(ranked) < 2:
        return []
    samples = [{o: _slice(lane, -neg_start, horizon) for o, lane in lanes.items()}
               for _, neg_start in sorted(ranked)[:8]]
    if upstream and any(lane.get("models") for lane in lanes.values()):
        pending = defaultdict(Counter)
        for row in signals:
            if row["minute"] > now:
                continue
            origin = row["origin"]
            lane = lanes.get(origin)
            if lane and row["cargo"] == cargo and row["minute"] + lane.get("lag", 0) > now:
                pending[origin][row["minute"]] += row["boxes"]
        for origin, lane in lanes.items():
            _adjust(lane, samples, origin, history.get(origin), now, horizon, period, pending[origin])
    return samples
