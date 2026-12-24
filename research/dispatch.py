"""Event-driven dispatch for a single destination/cargo partition."""
import heapq
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import groupby, permutations

from src.dispatch import Dock
from .predict import scenarios
from .pricing import first_loads, make_path, route_quote, short_quote

SHORT = ("short_stock", "short_history")
POLICIES = ("direct", "stock", "joint", "history", "upstream", *SHORT)


@dataclass
class Boarding:
    loads: list = field(default_factory=list)


class Dispatcher:
    def __init__(self, problem, capacities, destination, cargo, policy, solver,
                 model=None, signals=(), period=1440, trace=False):
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy {policy}")
        self.routes = problem.routes
        self.dest = destination
        self.cargo = cargo
        self.wait = problem.max_wait
        self.policy = policy
        self.solver = solver
        self.model = model
        self.period = period
        self.signals = signals
        self.trace = trace
        self.predict = policy in ("history", "upstream")
        self.reserve = policy != "stock"
        self.flex = policy in ("joint", "history", "upstream")
        self.caps = {a: capacities.get((a, cargo), problem.capacity)
                     for a, d in problem.routes if d == destination}
        self.docks = {name: Dock() for name in sorted(self.caps)}
        self.history = {s: dock.history for s, dock in self.docks.items()}
        self.paths = []
        if policy != "direct":
            for count in range(2, 4 if self.flex else 3):
                for stations in permutations(self.docks, count):
                    path = make_path(self.routes, stations, self.dest)
                    if path is None or max(path.delays) > self.wait:
                        continue
                    if policy in SHORT:
                        a, b = stations
                        if self.routes[a, b].cost >= self.routes[a, self.dest].cost:
                            continue
                    self.paths.append(path)
        self.first = None
        self.trips = []
        self.log = []
        self.arrivals = []
        self.limits = {}
        self.metrics = defaultdict(int)

    def snapshot(self, stations, now):
        return {s: self.docks[s].snapshot(now, self.routes[s, self.dest].cost, self.reserve)
                for s in stations}

    def samples(self, path, now):
        if not self.predict:
            return []
        horizon = max(path.offsets) + 2 * self.wait
        key = tuple(sorted(path.stations)), horizon
        if key not in self.cache:
            self.cache[key] = scenarios(self.model, key[0], self.dest, self.cargo, now,
                                        horizon, self.history, self.signals,
                                        upstream=self.policy == "upstream")
        return self.cache[key]

    def open_paths(self, now):
        """Recalculate feasible clocks after each loading or release event."""
        for path in self.paths:
            a = path.stations[0]
            if not self.docks[a].boxes:
                continue
            docks = [self.docks[s] for s in path.stations]
            if self.policy in SHORT:
                if any(d.inbound for d in docks) or not docks[1].history.times:
                    continue
                latest = docks[0].oldest + self.wait - path.delays[0]
                if latest < now:
                    continue
                clocks = [latest]
                if docks[1].boxes:
                    clocks.append(docks[1].oldest + self.wait - path.offsets[1])
                yield path, min(t for t in clocks if t >= now)
                continue
            if not self.predict and any(not d.boxes for d in docks):
                continue
            if self.predict and any(not d.boxes and not d.history.times for d in docks[1:]):
                continue
            latest = min(dock.oldest + self.wait - delay
                         for dock, delay in zip(docks, path.delays) if dock.boxes)
            if latest >= now:
                yield path, latest

    def record(self, path, now, quote, stage, first_load):
        self.metrics["quotes"] += 1
        self.metrics["historical"] += int(quote["samples"] > 0)
        row = dict(minute=now, origin=path.stations[0], stations=list(path.stations),
                   destination=self.dest, cargo=self.cargo, stage=stage, chosen=False,
                   source_load=first_load, offsets=list(path.offsets), **quote)
        if self.trace:
            row["visible"] = [self.docks[s].boxes for s in path.stations]
            row["incoming"] = [sum(room for at, room, _ in self.docks[s].inbound
                                   if at <= now + offset) if self.reserve else 0
                               for s, offset in zip(path.stations, path.offsets)]
            self.log.append(row)
        return row

    def price(self, path, now, stage):
        states = self.snapshot(path.stations, now)
        a = path.stations[0]
        stock = self.docks[a].boxes
        if self.policy in SHORT:
            quote = short_quote(now, self.first, self.wait, self.period, path, states,
                                self.caps, self.policy == "short_history")
            if quote is not None:
                yield self.record(path, now, quote, stage, stock)
            return
        loads = [stock]
        if self.flex:
            loads = first_loads(stock, self.caps[a],
                                [self.docks[s].boxes for s in path.stations[1:]])
        samples = self.samples(path, now)
        for load in loads:
            quote = route_quote(path, states, self.caps, self.wait, samples, load)
            yield self.record(path, now, quote, stage, load)

    def choose(self, now):
        options = list(self.open_paths(now))
        candidates = []
        active = set()

        def consider(path, stage):
            for row in self.price(path, now, stage):
                if row["score"] <= 0 or not all(q > 0 for q in row["predicted"][1:]):
                    continue
                candidates.append((path, row))
                active.update(path.stations)

        for path, latest in options:
            if latest == now:
                consider(path, "departure")
        if not candidates:
            return
        if self.flex:
            # Include feasible early departures competing for these same docks.
            contested = active.copy()
            for path, latest in options:
                if latest > now and contested.intersection(path.stations):
                    consider(path, "alternative")
            indices = self.solver.choose([(p.stations, row["score"]) for p, row in candidates])
        else:
            # Original short mode ranks by gain, pickup and station order.
            indices, occupied = [], set()
            for i in sorted(range(len(candidates)), key=lambda j: (
                    -candidates[j][1]["score"], -candidates[j][1]["predicted"][1],
                    candidates[j][0].stations)):
                stops = candidates[i][0].stations
                if not occupied.intersection(stops):
                    occupied.update(stops)
                    indices.append(i)
        for i in indices:
            path, row = candidates[i]
            row["chosen"] = True
            self.depart(now, path.stations[0], row["source_load"], path, row)

    def board(self, truck, station, now, requested):
        dock = self.docks[station]
        room = truck["capacity"] - sum(stop["boxes"] for stop in truck["stops"])
        available = dock.boxes
        boxes = min(requested, room, available)
        boarding = Boarding()
        if boxes:
            deadline = dock.oldest + self.wait + self.routes[station, self.dest].minutes
            current = self.limits.get(truck["id"], deadline)
            self.limits[truck["id"]] = min(current, deadline)
            dock.load(boarding, now, boxes)
        truck["stops"].append(dict(station=station, minute=now, boxes=boxes, available=available,
                                   held_back=min(room, available) - boxes,
                                   loads=[{"order_id": item.order_id, "boxes": item.boxes}
                                          for item in boarding.loads]))
        return room - boxes

    def drive(self, truck, now, target):
        station = truck["stops"][-1]["station"]
        leg = self.routes[station, target]
        truck["cost"] += leg.cost
        eta = now + leg.minutes
        if target == self.dest:
            truck["arrival"] = eta
            if eta > self.limits.pop(truck["id"]):
                raise ValueError("A route would miss a delivery deadline")
        else:
            heapq.heappush(self.arrivals, (eta, truck["id"], target))

    def depart(self, now, station, load, path=None, row=None):
        vehicle = len(self.trips)
        truck = dict(id=vehicle, origin=station, destination=self.dest, cargo=self.cargo,
                     departure=now, capacity=self.caps[station], cost=0, stops=[])
        self.trips.append(truck)
        room = self.board(truck, station, now, load)
        if not path:
            self.drive(truck, now, self.dest)
            return
        row["vehicle"] = vehicle
        truck["planned"] = list(path.stations)
        for i, stop in enumerate(path.stations[1:], start=1):
            self.docks[stop].inbound.append((now + path.offsets[i], room, vehicle))
            room = max(0, room - round(row["predicted"][i]))
        self.drive(truck, now, path.stations[1])

    def onward(self, truck, now, here, room):
        """Reconsider the last pickup using only the state at the second dock."""
        visited = {here, truck["origin"]}
        winner = None
        for station, dock in self.docks.items():
            if station in visited or not dock.boxes:
                continue
            path = make_path(self.routes, (here, station), self.dest)
            if path is None or now + path.duration > self.limits[truck["id"]]:
                continue
            if now + path.delays[1] > dock.oldest + self.wait:
                continue
            states = self.snapshot(path.stations, now)
            middle = self.docks[here]
            if middle.boxes and now + path.delays[0] > middle.oldest + self.wait:
                continue
            for load in first_loads(middle.boxes, room, [dock.boxes]):
                quote = route_quote(path, states, self.caps, self.wait,
                                    self.samples(path, now), load, onboard=room)
                row = self.record(path, now, quote, "continuation", load)
                row["vehicle"] = truck["id"]
                if quote["predicted"][1] > 0 and quote["score"] > 0:
                    if winner is None or row["score"] > winner["score"]:
                        winner = row
        if winner is None:
            return self.dest, room
        winner["chosen"] = True
        stop = winner["stations"][1]
        at = now + winner["offsets"][1]
        self.docks[stop].inbound.append((at, room - winner["source_load"], truck["id"]))
        return stop, winner["source_load"]

    def arrive(self, now, vehicle, station):
        truck = self.trips[vehicle]
        # Cancel the tentative third stop before evaluating it again.
        for dock in self.docks.values():
            dock.inbound = [booking for booking in dock.inbound if booking[2] != vehicle]
        room = truck["capacity"] - sum(s["boxes"] for s in truck["stops"])
        target, load = self.dest, room
        if self.flex and len(truck["stops"]) == 1 and room:
            target, load = self.onward(truck, now, station, room)
        # Directed travel times need not obey the triangle inequality. Skipping
        # an emptied third stop can break a promise made at the first dock.
        if target == self.dest and now + self.routes[station, self.dest].minutes > self.limits[vehicle]:
            target = truck["planned"][2]
            eta = now + self.routes[station, target].minutes
            space = max(0, room - self.docks[station].boxes)
            self.docks[target].inbound.append((eta, space, vehicle))
        self.board(truck, station, now, load)
        self.drive(truck, now, target)

    def step(self, now, released):
        self.cache = {}
        for order in released:
            self.docks[order.origin].receive(order)
        for name, dock in self.docks.items():
            while dock.boxes >= self.caps[name]:
                self.depart(now, name, self.caps[name])
        while self.arrivals and self.arrivals[0][0] == now:
            _, vehicle, station = heapq.heappop(self.arrivals)
            self.arrive(now, vehicle, station)
        if self.policy != "direct":
            self.choose(now)
        for name, dock in self.docks.items():
            if dock.boxes and dock.oldest + self.wait == now:
                self.depart(now, name, dock.boxes)

    def run(self, orders):
        schedule = iter(groupby(orders, key=lambda o: o.minute))
        release, batch = next(schedule, (None, ()))
        now = self.first = release
        while now is not None:
            if now == release:
                self.step(now, batch)
                release, batch = next(schedule, (None, ()))
            else:
                self.step(now, ())
            ticks = [release] if release is not None else []
            ticks.extend(d.oldest + self.wait for d in self.docks.values() if d.boxes)
            if self.arrivals:
                ticks.append(self.arrivals[0][0])
            ticks.extend(t for _, t in self.open_paths(now + 1))
            now = min(ticks, default=None)
        return self.trips
