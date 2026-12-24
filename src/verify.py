"""Audit a completed dispatch plan without relying on the planner's state."""

from collections import Counter, defaultdict
from typing import List

from .model import Problem, Trip


def _schedule(problem: Problem, trip: Trip):
    """Reconstruct pickup times, final arrival and total fare from the route map."""
    stops = [trip.origin, trip.destination]
    if trip.via is not None:
        stops.insert(1, trip.via)
    if len(set(stops)) != len(stops):
        raise ValueError(f"Repeated stop in route {stops}")
    if type(trip.departure) is not int or trip.departure < 0:
        raise ValueError(f"Invalid departure at {trip.origin}")

    pickup_times = {}
    minute = trip.departure
    cost = 0
    for start, end in zip(stops, stops[1:]):
        leg = problem.routes.get((start, end))
        if leg is None:
            raise ValueError(f"Missing route {start} -> {end}")
        pickup_times[start] = minute
        minute += leg.minutes
        cost += leg.cost

    if type(trip.arrival) is not int or trip.arrival != minute:
        raise ValueError(f"Expected arrival at minute {minute} for {stops}")
    if type(trip.cost) is not int or trip.cost != cost:
        raise ValueError(f"Expected cost {cost} for {stops}")
    return pickup_times


def verify(problem: Problem, trips: List[Trip]) -> None:
    """Raise ValueError on an infeasible trip, missing freight or FIFO violation."""
    orders = {order.id: order for order in problem.orders}
    if len(orders) != len(problem.orders):
        raise ValueError("Duplicate order ID")
    packed = Counter()
    queue_times = defaultdict(list)

    for index, trip in enumerate(trips, start=1):
        pickup_times = _schedule(problem, trip)
        if not any(load.station == trip.origin for load in trip.loads):
            raise ValueError(f"Trip {index} departs empty")
        aboard = 0
        for load in trip.loads:
            order = orders.get(load.order_id)
            if order is None:
                raise ValueError(f"Unknown order {load.order_id}")
            if type(load.boxes) is not int or load.boxes <= 0:
                raise ValueError(f"Invalid box count for {order.id}")
            aboard += load.boxes
            if aboard > problem.capacity:
                raise ValueError(f"Trip {index} exceeds capacity")
            if (load.station, trip.destination, trip.cargo) != (
                order.origin, order.destination, order.cargo
            ):
                raise ValueError(f"Wrong station, destination or cargo for {order.id}")
            if type(load.minute) is not int or pickup_times.get(load.station) != load.minute:
                raise ValueError(f"Truck not at {load.station} when loading {order.id}")
            if load.minute < order.minute:
                raise ValueError(f"Order {order.id} loaded before release")
            direct = problem.routes.get((order.origin, order.destination))
            if direct is None:
                raise ValueError(f"Missing direct route for {order.id}")
            if trip.arrival > order.minute + problem.max_wait + direct.minutes:
                raise ValueError(f"Late delivery for {order.id}")

            packed[order.id] += load.boxes
            lane = (order.origin, order.destination, order.cargo)
            queue_times[lane].append((order.minute, load.minute))

    for order in problem.orders:
        if packed[order.id] != order.boxes:
            raise ValueError(f"Order {order.id} expected {order.boxes} boxes, got {packed[order.id]}")

    # Sorting by pickup time within release ties permits either truck to load first.
    for lane, times in queue_times.items():
        times.sort()
        if any(later[1] < earlier[1] for earlier, later in zip(times, times[1:])):
            raise ValueError(f"Out-of-order pickup on {lane}")
