"""Online dispatch with one optional pickup and hard delivery deadlines."""
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from itertools import groupby

from .forecast import History, Snapshot, Visit, estimate
from .model import Load, Trip
from .verify import verify


POLICIES = ("direct", "stock", "reserved", "forecast")


class Dock:
    def __init__(self):
        self.queue = deque()
        self.boxes = 0
        self.history = History()
        self.inbound = []

    @property
    def oldest(self):
        return self.queue[0][0].minute

    def receive(self, order):
        self.queue.append((order, order.boxes))
        self.boxes += order.boxes
        self.history.add(order.minute, order.boxes)

    def load(self, trip, now, room):
        while self.queue and room:
            order, available = self.queue.popleft()
            count = min(available, room)
            trip.loads.append(Load(order.id, count, now, order.origin))
            if count < available:
                self.queue.appendleft((order, available - count))
            self.boxes -= count
            room -= count

    def snapshot(self, now, fare, reserve):
        stock = [(o.minute - now, count) for o, count in self.queue]
        visits = [Visit(at - now, room) for at, room, _ in self.inbound] if reserve else []
        return Snapshot(stock, self.history, visits, fare)


@dataclass(frozen=True)
class Option:
    origin: str
    via: str
    lead: int
    minutes: int
    cost: int
    latest: int


class Dispatch:
    """One independent stream per destination and cargo class."""

    def __init__(self, problem, policy, destination, cargo):
        self.capacity = problem.capacity
        self.wait = problem.max_wait
        self.routes = problem.routes
        self.policy = policy
        self.destination = destination
        self.cargo = cargo
        self.docks = defaultdict(Dock)
        self.trips = []
        self.decisions = []

    def direct(self, origin, now):
        route = self.routes[origin, self.destination]
        trip = Trip(origin, None, self.destination, self.cargo,
                    now, now + route.minutes, route.cost)
        self.docks[origin].load(trip, now, self.capacity)
        self.trips.append(trip)

    def candidates(self):
        if self.policy == "direct":
            return
        active = sorted(name for name, dock in self.docks.items() if dock.boxes)
        for origin in active:
            direct = self.routes[origin, self.destination]
            for via in active:
                leg = self.routes.get((origin, via))
                if leg is None:
                    continue
                tail = self.routes[via, self.destination]
                duration = leg.minutes + tail.minutes
                extra = max(0, duration - direct.minutes)
                latest = min(self.docks[origin].oldest + self.wait - extra,
                             self.docks[via].oldest + self.wait - leg.minutes)
                yield Option(origin, via, leg.minutes, duration, leg.cost + tail.cost, latest)

    def best_option(self, now):
        best = None
        best_key = (0, 0)
        for option in self.candidates():
            if option.latest != now:
                continue
            a, b = option.origin, option.via
            reserve = self.policy in ("reserved", "forecast")
            source = self.docks[a].snapshot(now, self.routes[a, self.destination].cost, reserve)
            stop = self.docks[b].snapshot(now, self.routes[b, self.destination].cost, reserve)
            visit = Visit(option.lead, self.capacity - self.docks[a].boxes)
            quote = estimate(now, source, stop, visit, option.cost,
                             self.capacity, self.wait, self.policy == "forecast")
            log = dict(minute=now, origin=a, via=b, destination=self.destination,
                       cargo=self.cargo, eta=now + option.lead, visible=self.docks[b].boxes,
                       inbound_room=sum(v.room for v in stop.visits if v.eta <= option.lead),
                       chosen=False, **asdict(quote))
            self.decisions.append(log)
            if quote.boxes > 0 and quote.score > 0 and (quote.score, quote.boxes) > best_key:
                best_key = (quote.score, quote.boxes)
                best = option, log
        return best

    def pool(self, now):
        # Commit one vehicle at a time, then reprice the remaining options.
        while True:
            best = self.best_option(now)
            if best is None:
                return
            option, log = best
            log["chosen"] = True
            trip = Trip(option.origin, option.via, self.destination, self.cargo,
                        now, now + option.minutes, option.cost)
            source = self.docks[option.origin]
            room = self.capacity - source.boxes
            source.load(trip, now, self.capacity)
            self.trips.append(trip)
            self.docks[option.via].inbound.append((now + option.lead, room, trip))

    def step(self, now, released):
        for order in released:
            self.docks[order.origin].receive(order)
        for name, dock in sorted(self.docks.items()):
            while dock.boxes >= self.capacity:
                self.direct(name, now)
            later = []
            for at, room, trip in dock.inbound:
                if at == now:
                    dock.load(trip, now, room)
                else:
                    later.append((at, room, trip))
            dock.inbound = later
        if self.policy != "direct":
            self.pool(now)
        for name, dock in sorted(self.docks.items()):
            if dock.boxes and dock.oldest + self.wait == now:
                self.direct(name, now)

    def run(self, orders):
        releases = iter(groupby(orders, key=lambda o: o.minute))
        release, batch = next(releases, (None, ()))
        now = release
        while now is not None:
            if now == release:
                self.step(now, batch)
                release, batch = next(releases, (None, ()))
            else:
                self.step(now, ())
            events = [release] if release is not None else []
            for dock in self.docks.values():
                if dock.boxes:
                    events.append(dock.oldest + self.wait)
                events.extend(at for at, _, _ in dock.inbound)
            events.extend(o.latest for o in self.candidates() if o.latest > now)
            now = min(events, default=None)


def simulate(problem, policy):
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy}")
    streams = defaultdict(list)
    for order in problem.orders:
        streams[order.destination, order.cargo].append(order)
    trips, decisions = [], []
    for (destination, cargo), orders in streams.items():
        dispatcher = Dispatch(problem, policy, destination, cargo)
        dispatcher.run(orders)
        trips.extend(dispatcher.trips)
        decisions.extend(dispatcher.decisions)
    trips.sort(key=lambda t: t.departure)
    decisions.sort(key=lambda d: d["minute"])
    verify(problem, trips)
    return trips, decisions
