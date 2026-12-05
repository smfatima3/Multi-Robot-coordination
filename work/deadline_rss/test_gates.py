"""Synthetic pre-receipt tests, with no held-out simulator data."""
import json
import unittest

from gates import admit, fit, score, simple_score


class TestDeadlineGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = dict(known=0, slack=35, distance=5, capacity=7, eligible=True, focal=44517)
        cls.other = dict(cls.f, known=1, slack=90)
        rows = [dict(features=cls.f, effect=int(i % 3 == 0), baseline_late=1) for i in range(180)]
        rows += [dict(features=cls.other, effect=-int(i % 5 == 0), baseline_late=0) for i in range(180)]
        cls.model = json.loads(json.dumps(fit(rows), allow_nan=False))

    def test_distinguishes_opportunities(self):
        self.assertGreater(score(self.f, self.model), score(self.other, self.model))
        self.assertTrue(admit("proposed", self.f, self.model, 3001, 100, 2))
        self.assertFalse(admit("proposed", self.other, self.model, 3001, 100, 2))
        self.assertAlmostEqual(self.model["coverage_focal"], .5)
        self.assertGreater(simple_score("lateness", self.f, self.model),
                           simple_score("lateness", self.other, self.model))

    def test_private_fields_irrelevant(self):
        spoofed = dict(self.f, actual_code=27, hidden_shelf=5, after_completion=12, focal=99999)
        for name in ("masked", "all", "random", "local", "urgent", "planner", "proposed", "clean"):
            self.assertEqual(admit(name, self.f, self.model, 543, 0, 3),
                             admit(name, spoofed, self.model, 543, 0, 3))
            self.assertFalse(admit(name, dict(self.f, eligible=False), self.model, 543, 0, 3))

    def test_empty_public_ticket(self):
        f = dict(self.f, focal=-1)
        self.assertTrue(admit("all", f, None, 100, 0, 1))
        for arm in ("proposed", "planner", "urgent", "random", "clean"):
            self.assertFalse(admit(arm, f, self.model, 100, 0, 1))

    def test_calibrated_shared_explicit_random_reference(self):
        count = sum(admit("random", self.f, self.model, j, 300, 1) for j in range(10000))
        self.assertTrue(4700 <= count <= 5300)
        self.assertEqual(admit("clean", self.f, self.model, 17, 0, 0),
                         admit("proposed", self.f, self.model, 17, 0, 0))


if __name__ == "__main__":
    unittest.main()
