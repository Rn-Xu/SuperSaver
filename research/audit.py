"""Independent load audit and a cost certificate derived entirely from the input."""
from collections import Counter, defaultdict
from heapq import heappop, heappush


def _number(record, name, minimum=0):
    value = record.get(name)
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {name}, expected an integer >= {minimum}")
    return value


def _capacity(problem, capacities, origin, cargo):
    value = capacities.get((origin, cargo), problem.capacity)
    if type(value) is not int or value < 1:
        raise ValueError(f"Invalid capacity for {origin}, {cargo}")
    return value


def _audit_trip(problem, capacities, orders, trip, packed, pickups):
    origin, dest, cargo = trip["origin"], trip["destination"], trip["cargo"]
    capacity = _capacity(problem, capacities, origin, cargo)
    if _number(trip, "capacity", 1) != capacity:
        raise ValueError("Capacity must come from the departure station and cargo class")
    stops = trip["stops"]
    if not isinstance(stops, list) or not 1 <= len(stops) <= 3:
        raise ValueError("A trip needs one to three loading stations")
    path = [s["station"] for s in stops] + [dest]
    if origin != path[0] or len(set(path)) != len(path):
        raise ValueError("Wrong departure station or repeated stop")

    minute = _number(trip, "departure")
    arrival = _number(trip, "arrival")
    fare = aboard = 0
    for stop, target in zip(stops, path[1:]):
        station = stop["station"]
        edge = problem.routes.get((station, target))
        if edge is None or _number(stop, "minute") != minute:
            raise ValueError(f"Missing route or incorrect pickup time at {station}")
        boxes = _number(stop, "boxes", 1 if station == origin else 0)
        available = _number(stop, "available")
        room = capacity - aboard
        if boxes > min(room, available):
            raise ValueError(f"Insufficient freight or space at {station}")
        if _number(stop, "held_back") != min(room, available) - boxes:
            raise ValueError(f"Incorrect held_back at {station}")
        if not isinstance(stop["loads"], list):
            raise ValueError("Expected a list of loads")
        counted = 0
        for load in stop["loads"]:
            order = orders.get(load["order_id"])
            if order is None or (order.origin, order.destination, order.cargo) != (station, dest, cargo):
                raise ValueError(f"Unknown or incompatible order at {station}")
            direct = problem.routes[station, dest]
            if not order.minute <= minute <= order.minute + problem.max_wait:
                raise ValueError(f"Pickup outside the allowed window for {order.id}")
            if arrival > order.minute + problem.max_wait + direct.minutes:
                raise ValueError(f"Late delivery for {order.id}")
            quantity = _number(load, "boxes", 1)
            counted += quantity
            packed[order.id] += quantity
            pickups[station, dest, cargo].append((order.minute, minute))
        if counted != boxes:
            raise ValueError(f"Load total disagrees with station total at {station}")
        aboard += boxes
        minute += edge.minutes
        fare += edge.cost
    if minute != arrival or fare != _number(trip, "cost", 1):
        raise ValueError("Route duration or fare does not match the directed legs")


def verify(problem, capacities, trips) -> None:
    """Rebuild all trips independently. Simultaneous pickups may be in any order."""
    orders = {o.id: o for o in problem.orders}
    if len(orders) != len(problem.orders):
        raise ValueError("Duplicate order ID")
    packed = Counter()
    pickups = defaultdict(list)
    for index, trip in enumerate(trips):
        try:
            _audit_trip(problem, capacities, orders, trip, packed, pickups)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Trip {index}: {exc}") from exc
    for order in orders.values():
        if packed[order.id] != order.boxes:
            raise ValueError(f"Unbalanced freight for {order.id}")
    for lane, times in pickups.items():
        times.sort()
        if any(right[1] < left[1] for left, right in zip(times, times[1:])):
            raise ValueError(f"FIFO violation on {lane}")


def _visits(windows, capacity):
    """Minimize capacitated visits to flexible intervals, ignoring routing.

    A first visit can move to the earliest deadline without losing a load.
    Fill it by earliest deadline: a displaced box has a later deadline and
    was already available, so it can take the earlier box's old position.
    Batch a large lot to avoid iterating over individual boxes or trucks.
    """
    windows = sorted(windows)
    heap = []
    cursor = count = 0
    while cursor < len(windows) or heap:
        while cursor < len(windows) and (not heap or windows[cursor][0] <= heap[0][0]):
            _, deadline, boxes = windows[cursor]
            heappush(heap, (deadline, boxes))
            cursor += 1
        _, boxes = heappop(heap)
        needed = (boxes + capacity - 1) // capacity
        count += needed
        free = needed * capacity - boxes
        while free and heap:
            deadline, remaining = heappop(heap)
            used = min(remaining, free)
            free -= used
            if remaining > used:
                heappush(heap, (deadline, remaining - used))
    return count


def _shortest_times(routes, destination):
    """Optimistic travel time to the terminal in at most three directed legs."""
    times = {destination: 0}
    for _ in range(3):
        previous = times.copy()
        for (a, b), edge in routes.items():
            if b in previous:
                candidate = edge.minutes + previous[b]
                times[a] = min(times.get(a, candidate), candidate)
    return times


def _group_bound(problem, capacities, dest, cargo, orders):
    by_station = defaultdict(list)
    for order in orders:
        by_station[order.origin].append(order)
    caps = {s: _capacity(problem, capacities, s, cargo) for s in by_station}
    maximum = max(caps.values())
    times = _shortest_times(problem.routes, dest)
    arrivals = [(o.minute + times[o.origin],
                 o.minute + problem.max_wait + problem.routes[o.origin, dest].minutes,
                 o.boxes) for o in orders]
    arrival_floor = _visits(arrivals, maximum)
    terminal_cap = min(edge.cost for (a, b), edge in problem.routes.items() if b == dest)
    prices = {0, terminal_cap}
    stations = []
    for station, items in sorted(by_station.items()):
        # A through vehicle must already carry at least one box from its origin.
        limit = max(caps[station], maximum - 1)
        windows = [(o.minute, o.minute + problem.max_wait, o.boxes) for o in items]
        visits = _visits(windows, limit)
        direct = problem.routes[station, dest]
        via = min((leg.cost for (a, b), leg in problem.routes.items()
                   if a == station and b != dest and b in times
                   and leg.minutes + times[b] <= direct.minutes + problem.max_wait),
                  default=direct.cost)
        prices.add(max(0, min(terminal_cap, direct.cost - via)))
        stations.append(dict(station=station, first_capacity=caps[station],
                             visit_capacity=limit, minimum_calls=visits,
                             direct_cost=direct.cost, next_leg_floor=min(via, direct.cost)))

    calls = [s["minimum_calls"] for s in stations]
    fleet = max(arrival_floor, max(calls), (sum(calls) + 2) // 3)

    # Each truck pays x out of its final edge. Each nonempty pickup can
    # additionally pay the smallest possible remaining charge on its own
    # outgoing edge. No edge pays twice, including visits with zero pickups.
    # The resulting lower bound is piecewise linear; test its breakpoints.
    def charge(row, x):
        return min(row["next_leg_floor"], row["direct_cost"] - x)

    def total(x):
        return fleet * x + sum(s["minimum_calls"] * charge(s, x) for s in stations)

    terminal = max(sorted(prices), key=total)
    for row in stations:
        row["unit_rate"] = charge(row, terminal)
    return dict(destination=dest, cargo=cargo, stations=stations,
                minimum_arrivals=arrival_floor, fleet_floor=fleet,
                terminal_charge=terminal, lower_bound=total(terminal))


def bound_certificate(problem, capacities):
    """Return a JSON-ready lower bound, not a feasible plan or an optimality claim."""
    groups = defaultdict(list)
    for order in problem.orders:
        groups[order.destination, order.cargo].append(order)
    rows = [_group_bound(problem, capacities, dest, cargo, orders)
            for (dest, cargo), orders in sorted(groups.items())]
    return dict(max_wait=problem.max_wait, groups=rows,
                lower_bound=sum(row["lower_bound"] for row in rows))


def lower_bound(problem, capacities) -> int:
    return bound_certificate(problem, capacities)["lower_bound"]
