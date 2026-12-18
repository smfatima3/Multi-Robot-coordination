"""Small deterministic checks on synthetic cases and disjoint smoke-test seeds."""
import unittest
from fleet import BLANK, T, Job, Shift, manifest, perturb, travel
from run import conditions, paired


class Checks(unittest.TestCase):
    def test_motion(self):
        self.assertEqual(travel(1), 2)
        self.assertGreater(travel(4, loaded=True), travel(4))
        self.assertAlmostEqual(travel(4, turns=2) - travel(4), 1.5)
        sim = Shift(20, [], 17, .8, 1, "private")
        self.assertEqual(sim.reserve("entry", 1, 3), (0, 3))
        self.assertEqual(sim.reserve("entry", 1, 4), (3, 7))
        self.assertEqual(sim.reserve("entry", 2, 3), (0, 3))

    def test_physical_observation(self):
        job = Job(5, 0, 100, 2, 7, .6, .5, 3, (0, 1, 2, 3))
        for coverage in (.25, 1):
            sim = Shift(20, [job], 19, .25, coverage, "clean")
            sim.arrival(0)
            sim.observe_peer(0, 1)
            sim.broadcast()
            self.assertEqual(sim.inbox, {})
            sim.observe_peer(0, 2)
            sim.broadcast()
            self.assertEqual(sim.inbox, {0: 2} if coverage == 1 else {})

    def test_fallback_and_window(self):
        # No observing peer. A wrong guess has to be recovered by physical retries.
        job = Job(5, 0, T, 3, 7, .2, .5, 0, (0, 1, 2, 3))
        sim = Shift(20, [job], 28, .25, 1, "masked")
        timely, stats, _ = sim.run()
        self.assertEqual((timely, stats["misses"]), ({0}, 3))
        sim = Shift(20, [job], 28, .8, 1, "masked")
        self.assertEqual(sim.run()[1]["misses"], 0)

    def test_masking_and_replay(self):
        jobs = manifest(20, 80, 120)
        a = Shift(20, jobs, 120, .25, 0, "masked").run()
        b = Shift(20, jobs, 120, .25, 1, "masked").run()
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[2], b[2])
        clean = Shift(20, jobs, 120, .25, 0, "clean").run()
        self.assertEqual(clean[2], a[2])
        first = list(paired(50, 80, 212))
        self.assertEqual(len(first), len(list(conditions())))
        self.assertEqual(first, list(paired(50, 80, 212)))

    def test_channel(self):
        for symbol in range(BLANK, 4):
            self.assertEqual(perturb(symbol, 0), symbol)
            self.assertNotEqual(perturb(symbol, .999999), symbol)


if __name__ == "__main__":
    unittest.main()
