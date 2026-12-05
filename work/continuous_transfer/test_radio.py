"""Synthetic checks for the prospective continuous-warehouse radio (zero rollouts)."""

import math
import unittest
from types import SimpleNamespace

import numpy as np

from radio import BLANK, Radio, SLOTS, privatize, retain_probability


def empty_patches():
    return [({}, set()) for _ in range(4)]


class TestRadio(unittest.TestCase):
    def setUp(self):
        # Input rack numbering intentionally differs from coordinate sorting.
        racks = [(10, 6), (9, 5), (8, 6), (10, 7), (8, 9), (1, 1), (12, 7), (8, 5)]
        owners = {coord: owner for coord, owner in zip(racks, [0, 0, 0, 0, 0, 0, 1, 2])}
        self.layout = SimpleNamespace(racks=racks, owners=owners)
        self.pos = [(0, 0), (10, 6), (30, 30), (40, 40)]
        self.patches = empty_patches()
        self.radio = Radio(self.layout, 12345)

    def slot(self, t=0, carrying=(False,) * 4):
        self.radio.observe(self.patches, t)
        return self.radio.slot(self.pos, carrying, self.patches, t)

    def test_catalog_geometry_and_labels_do_not_read_peer_bits(self):
        classes, known, clean, _, catalogs = self.slot()
        self.assertEqual(catalogs, [(), (2, 1, 0), (), ()])
        self.assertEqual(classes, [2, 0, 0, 0])
        self.assertEqual(known, [set()] * 4)
        self.assertEqual(clean, [BLANK] * 4)
        self.patches[1][0].update({(9, 5): True, (8, 6): True})
        revised = self.slot()
        self.assertEqual((classes, known, catalogs), (revised[0], revised[1], revised[4]))
        self.assertEqual(revised[2], [BLANK, 2, BLANK, BLANK])
        self.patches[1][0].update({(8, 6): False, (10, 6): True})
        self.assertEqual(self.slot()[2][1], 1)

    def test_owner_sensor_boundary_and_carrying(self):
        self.pos[0] = (6, 4)
        catalogs = self.slot()[4]
        self.assertNotIn(2, catalogs[1])  # rack (8,6) at Chebyshev 2
        self.assertIn(1, catalogs[1])  # rack (9,5) at Chebyshev 3
        self.assertEqual(self.slot(carrying=(True, False, False, False))[0][0], 0)

    def test_local_memory_no_peer_write_ttl_and_negative(self):
        self.patches[1][0][(10, 6)] = True
        self.patches[0][0][(1, 1)] = True
        self.radio.observe(self.patches, 92)
        self.patches[0][0].clear()
        classes, known, *_ = self.slot(100)
        self.assertEqual(classes[0], 1)
        self.assertEqual(known, [{5}, set(), set(), set()])
        self.radio.observe(self.patches, 101)
        self.assertEqual(self.radio.memory[0], {})
        self.patches[0][0][(1, 1)] = True
        self.radio.observe(self.patches, 199)
        self.patches[0][0][(1, 1)] = False
        classes, known, *_ = self.slot(200)
        self.assertEqual(classes[0], 2)
        self.assertEqual(known[0], set())

    def test_packets_shared_by_replay_all_five_slots(self):
        radio2 = Radio(self.layout, 12345)
        for t in SLOTS:
            original = self.slot(t)
            radio2.observe(self.patches, t)
            self.assertEqual(radio2.slot(self.pos, [False] * 4, self.patches, t), original)
        self.assertEqual(len(np.unique(self.radio.slot_coins)), 40)
        with self.assertRaises(ValueError):
            self.slot(1)
        with self.assertRaises(ValueError):
            self.radio.slot(self.pos, [False] * 4, self.patches, 0)

    def test_rr_exact_transition_likelihood_ratios(self):
        # Integrate the actual sampler over the uniform partitions for every
        # input/output pair; the largest possible view has 25 racks plus blank.
        for k in range(1, 27):
            catalog = tuple(range(k - 1))
            symbols = (BLANK,) + catalog
            p = retain_probability(k)
            rows = []
            for truth in symbols:
                masses = {symbol: 0.0 for symbol in symbols}
                masses[privatize(truth, catalog, p / 2, 0.5)] += p
                for b in range(k - 1):
                    output = privatize(truth, catalog, (1 + p) / 2, (b + 0.5) / (k - 1))
                    masses[output] += (1 - p) / (k - 1)
                self.assertAlmostEqual(sum(masses.values()), 1)
                self.assertAlmostEqual(masses[truth], p)
                rows.append(list(masses.values()))
            eps = max(math.log(max(column) / min(column)) for column in zip(*rows))
            self.assertAlmostEqual(eps, 4 if k > 1 else 0)
            self.assertLessEqual(eps * len(SLOTS), 20 + 1e-12)


if __name__ == "__main__":
    unittest.main()
