"""All input series in these tests are generated here, independently of any dataset."""
import json
import unittest

from research.predict import fit, scenarios
from src.forecast import History, Visit, project
from src.model import Order


def completion(minute, boxes):
    return dict(minute=minute, origin="A", cargo="books", boxes=boxes)


def training_data():
    orders, signals = [], []
    minutes = [6, 13, 25, 5, 12, 18, 14, 9, 24]
    volumes = [8, 20, 12, 28, 4, 16, 32, 12, 16]
    for day, (offset, boxes) in enumerate(zip(minutes, volumes)):
        start = 120 * day
        signals.append(completion(start + offset, boxes))
        # The upstream feed does not know the two destinations.
        for dest, share in (("H", 1), ("K", 3)):
            orders.append(Order(f"a-{dest}-{day}", start + offset + 6, "A", dest,
                                "books", share * (boxes // 4)))
        orders.append(Order(f"b-{day}", start + 90, "B", "H", "books", day + 1))
    return orders, signals


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.orders, self.signals = training_data()
        self.model = fit(self.orders, self.signals, period=120)
        self.now = 9 * 120 + 10

    def test_learning_and_serialization(self):
        routes = self.model["lanes"]["books"]["A"]
        self.assertEqual(routes["H"]["lag"], 6)
        self.assertEqual(routes["H"]["share"], 0.25)
        self.assertEqual(routes["K"]["share"], 0.75)
        self.assertGreater(routes["H"]["models"]["6"]["wins"], 0)
        frozen = json.loads(json.dumps(self.model))
        args = (["A", "B"], "H", "books", self.now, 30, {}, [completion(self.now, 48)])
        self.assertEqual(scenarios(frozen, *args), scenarios(self.model, *args))

    def test_station_pairing_and_window_boundaries(self):
        windows = scenarios(self.model, ["A", "B"], "H", "books", self.now, 80, {}, [])
        self.assertEqual(len(windows), 8)
        for sample in windows:
            # B's staged quantity identifies the common historical day.
            self.assertEqual(sample["B"][0][0], 80)
            day = sample["B"][0][1] - 1
            event = self.signals[day]
            self.assertEqual(sample["A"], [(event["minute"] % 120 + 6 - 10, event["boxes"] // 4)])

    def test_nearby_completions_for_another_destination(self):
        orders, signals = [], []
        for day in range(8):
            for dest, offset in (("H", 5), ("K", 10), ("L", 15)):
                t = day * 120 + offset
                signals.append(completion(t, 12))
                orders.append(Order(dest + str(day), t + 12, "A", dest, "books", 12))
        model = fit(orders, signals, period=120)
        for lane in model["lanes"]["books"]["A"].values():
            self.assertEqual(lane["lag"], 12)
            self.assertAlmostEqual(lane["share"], 1 / 3)

    def test_no_future_signal_or_late_history_leak(self):
        history = History()
        history.add(self.now, 3)
        args = (self.model, ["A"], "H", "books", self.now, 13, {"A": history})
        known = [completion(self.now, 36)]
        before = scenarios(*args, known)
        history.add(self.now + 1, 500)
        after = scenarios(*args, known + [completion(self.now + 1, 999)])
        self.assertEqual(after, before)
        self.assertEqual(scenarios(self.model, ["A"], "H", "books", 100, 30, {}, []), [])

    def test_upstream_changes_actual_pickup_quote(self):
        args = (self.model, ["A"], "H", "books", self.now, 6, {})
        signals = [completion(self.now, 64)]
        ordinary = scenarios(*args, signals, upstream=False)
        corrected = scenarios(*args, signals)
        self.assertEqual(ordinary, scenarios(*args, []))
        self.assertEqual(ordinary, scenarios(*args, [completion(self.now - 6, 64)]))

        def pickups(samples):
            return sum(project([], row["A"], 50, 20, [], Visit(6, 20))[1] for row in samples)

        self.assertGreater(pickups(corrected), pickups(ordinary))
        self.assertTrue(all(0 < t <= 6 and q > 0 for row in corrected for t, q in row["A"]))

    def test_missing_training_data(self):
        args = (["A"], "H", "books", self.now, 14, {}, [])
        self.assertEqual(scenarios(fit([], [], period=120), *args), [])
        self.assertEqual(scenarios(fit(self.orders[:3], [], period=120), *args), [])
        self.assertEqual(scenarios(self.model, ["X"], "H", "books", self.now, 30, {}, []), [])
        with self.assertRaises(ValueError):
            fit([], [], period=0)

    def test_no_signal_model_uses_paired_history(self):
        model = fit(self.orders, [], period=120)
        args = (model, ["A", "B"], "H", "books", self.now, 15, {})
        self.assertTrue(scenarios(*args, []))
        self.assertEqual(scenarios(*args, []), scenarios(*args, [completion(self.now, 40)]))
