"""Feasibility and bound checks using small networks with known answers."""
import copy
import json
import unittest
from dataclasses import replace
from pathlib import Path

from research.audit import bound_certificate, lower_bound, verify
from src.model import Order, Problem, Route, read_problem


def stop(name, minute, boxes, order):
    loads = [dict(order_id=order, boxes=boxes)] if boxes else []
    return dict(station=name, minute=minute, boxes=boxes, loads=loads,
                available=boxes, held_back=0)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.p = Problem(6, 8, {
            ("A", "B"): Route(2, 4), ("B", "C"): Route(2, 4),
            ("A", "H"): Route(9, 50), ("B", "H"): Route(6, 22),
            ("C", "H"): Route(4, 5),
        }, [Order("a", 0, "A", "H", "books", 4), Order("b", 2, "B", "H", "books", 3),
            Order("c", 4, "C", "H", "books", 3)])
        self.caps = {("A", "books"): 10, ("B", "books"): 4}
        self.trip = dict(origin="A", destination="H", cargo="books", cost=13,
                         departure=0, arrival=8, capacity=10, stops=[
                             stop("A", 0, 4, "a"), stop("B", 2, 3, "b"), stop("C", 4, 3, "c")
                         ])

    def test_three_stops_keep_the_departure_capacity(self):
        verify(self.p, self.caps, [self.trip])
        self.assertEqual(lower_bound(self.p, self.caps), 13)
        self.assertLess(lower_bound(self.p, self.caps), 50 + 22 + 5)

    def test_nonempty_start_and_empty_intermediate(self):
        p = replace(self.p, orders=self.p.orders[::2])
        self.trip["stops"][1] = stop("B", 2, 0, None)
        verify(p, self.caps, [self.trip])
        self.assertLessEqual(lower_bound(p, self.caps), self.trip["cost"])
        self.trip["stops"][0] = stop("A", 0, 0, None)
        with self.assertRaises(ValueError):
            verify(replace(p, orders=p.orders[1:]), self.caps, [self.trip])

    def test_rejects_tampering(self):
        for field, value in [("cost", 12), ("capacity", 11), ("arrival", 9),
                             ("destination", "C"), ("cargo", "tools"), ("origin", "B")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify(self.p, self.caps, [{**self.trip, field: value}])
        for field, value in [("boxes", 2), ("held_back", 1), ("minute", 3),
                             ("available", 2), ("station", "A"), ("loads", [])]:
            bad = copy.deepcopy(self.trip)
            bad["stops"][1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify(self.p, self.caps, [bad])
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            verify(self.p, self.caps, [])

    def test_early_pickup_and_overload(self):
        late_order = replace(self.p.orders[2], minute=5)
        with self.assertRaisesRegex(ValueError, "Pickup outside"):
            verify(replace(self.p, orders=self.p.orders[:2] + [late_order]), self.caps, [self.trip])
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            verify(self.p, {("A", "books"): 9}, [dict(self.trip, capacity=9)])

    def test_loading_and_arrival_are_distinct_constraints(self):
        # This faster detour still arrives on time for A, but picks up too late.
        for s in self.trip["stops"]:
            s["minute"] += 9
        self.trip.update(departure=9, arrival=17)
        with self.assertRaisesRegex(ValueError, "Pickup outside"):
            verify(self.p, self.caps, [self.trip])
        self.p.routes["C", "H"] = Route(14, 5)
        for s in self.trip["stops"]:
            s["minute"] -= 9
        self.trip.update(departure=0, arrival=18)
        with self.assertRaisesRegex(ValueError, "Late delivery"):
            verify(self.p, self.caps, [self.trip])

    def test_fifo_and_partial_first_load(self):
        a = replace(self.p.orders[0], boxes=1)
        b = replace(a, id="b", minute=1)
        p = replace(self.p, orders=[a, b])
        trips = [dict(self.trip, departure=t, arrival=t + 9, cost=50, stops=[stop("A", t, 1, oid)])
                 for t, oid in [(3, "b"), (4, "a")]]
        trips[0]["stops"][0].update(available=2, held_back=1)
        with self.assertRaisesRegex(ValueError, "FIFO"):
            verify(p, self.caps, trips)
        trips[0]["stops"][0]["loads"][0]["order_id"] = "a"
        trips[1]["stops"][0]["loads"][0]["order_id"] = "b"
        verify(p, self.caps, trips)

    def test_story_bound_is_attainable_and_recomputable(self):
        story = read_problem(Path(__file__).resolve().parents[1] / "data" / "story.json")
        certificate = json.loads(json.dumps(bound_certificate(story, {})))
        self.assertEqual(certificate["lower_bound"], 252)
        group = certificate["groups"][0]
        value = group["terminal_charge"] * group["fleet_floor"]
        value += sum(s["minimum_calls"] * s["unit_rate"] for s in group["stations"])
        self.assertEqual(value, certificate["lower_bound"])

    def test_time_windows_and_separate_cargo_classes(self):
        first = self.p.orders[0]
        second = replace(first, id="second", minute=9)
        second_class = replace(first, id="tools", cargo="tools")
        p = Problem(10, 8, {("A", "H"): Route(5, 50)}, [first, second, second_class])
        self.assertEqual(lower_bound(p, {}), 150)
        self.assertEqual(lower_bound(replace(p, max_wait=9), {}), 100)
        self.assertEqual(lower_bound(replace(p, orders=[]), {}), 0)
