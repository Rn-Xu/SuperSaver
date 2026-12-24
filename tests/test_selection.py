"""Verify joint route selection independently of dispatch and forecasting."""
import random
import shutil
import unittest
from fractions import Fraction

from research.selection import MAX_CONNECTED_STOPS, Selector


def exhaustive_value(offers):
    """Enumerate every subset for small fixtures, without the solver's DP."""
    optimum = 0
    for subset in range(1 << len(offers)):
        occupied = set()
        total = 0
        for i, (stations, value) in enumerate(offers):
            if subset & (1 << i):
                if occupied.intersection(stations):
                    break
                occupied.update(stations)
                total += Fraction(str(value))
        else:
            optimum = max(optimum, total)
    return optimum


def fixtures():
    rng = random.Random(318)
    for _ in range(90):
        stops = range(rng.randint(3, 8))
        offers = []
        for _ in range(rng.randint(1, 8)):
            route = tuple(rng.sample(stops, rng.choice((2, 3))))
            offers.append((route, rng.randint(-10, 85) / 10))
        yield offers


class SelectionTests(unittest.TestCase):
    def test_two_simultaneous_departures_beat_the_best_single_offer(self):
        offers = [(("A", "B"), 10), (("A", "C"), 7), (("B", "D"), 7)]
        self.assertEqual(Selector().choose(offers), [1, 2])

    def test_all_loading_stops_are_exclusive(self):
        offers = [(("A", "B", "C"), 13), (("C", "D"), 6),
                  (("B", "E"), 6), (("F", "G"), 3)]
        self.assertEqual(Selector().choose(offers), [0, 3])

    def test_decimal_tie_and_input_order(self):
        offers = [(("A", "B"), 0.3), (("A", "C"), 0.1), (("B", "D"), 0.2)]
        self.assertEqual(Selector().choose(offers), [0])
        self.assertEqual(Selector().choose(offers[::-1]), [0, 1])

    def test_component_limit_applies_locally(self):
        independent = [((i, i + 100), i + 1) for i in range(40)]
        self.assertEqual(Selector().choose(independent), list(range(40)))
        connected = [((i, i + 1), 1) for i in range(MAX_CONNECTED_STOPS)]
        with self.assertRaisesRegex(ValueError, "connected loading stops"):
            Selector().choose(connected)

    def test_empty_bad_and_nonprofitable_offers(self):
        pick = Selector().choose
        self.assertEqual(pick([]), [])
        self.assertEqual(pick([(("A", "B"), -1), (("C", "D"), 0)]), [])
        for bad in [(("X", "X"), 4), (("X",), 1), (("A", "B"), float("nan"))]:
            with self.assertRaises(ValueError):
                pick([bad])
        with self.assertRaises(ValueError):
            Selector("unsupported")

    def test_against_exhaustive_search(self):
        with Selector() as solver:
            for offers in fixtures():
                indices = solver.choose(offers)
                stations = [s for i in indices for s in offers[i][0]]
                self.assertEqual(indices, sorted(indices))
                self.assertEqual(len(stations), len(set(stations)))
                value = sum(Fraction(str(offers[i][1])) for i in indices)
                self.assertEqual(value, exhaustive_value(offers))

    @unittest.skipUnless(shutil.which("node"), "Node.js not installed")
    def test_node_parity_and_reuse(self):
        reference = Selector()
        with Selector("node") as node:
            for offers in fixtures():
                self.assertEqual(node.choose(offers), reference.choose(offers))
            tied = [((0, 1), 0.3), ((0, 2), 0.1), ((1, 3), 0.2)]
            self.assertEqual(node.choose(tied), [0])
            large = [((0, 1), 2**54), ((0, 2), 2**54 + 1)]
            self.assertEqual(node.choose(large), [1])
        self.assertEqual(node.choose([((1, 2), 1)]), [0])
