"""Disjoint synthetic/smoke checks for external workload and release interventions."""
import unittest

from sim import simulate


class LedgerTest(unittest.TestCase):
    def test_unchanged_workload_and_omission_prefix(self):
        # A valid smoke start may naturally have no addressed payload. Find a
        # disjoint synthetic fixture exercising both always-included branches.
        for seed in range(13779, 13811):
            factual = simulate(seed, "original", "moderate", "original", "masked")
            rows = factual["slots"]
            if {bool(r["available"]) for r in rows if r["eligible"]} == {False,True}:
                break
        else:
            self.fail("Smoke fixtures did not exercise both payload branches")
        self.assertEqual(len(rows), 20)
        for has_payload in (False, True):
            s = next(r for r in rows if r["eligible"] and bool(r["available"]) == has_payload)
            omitted = simulate(seed, "original", "moderate", "original", "masked",
                               override=(s["t"],s["i"],True))
            self.assertEqual(factual["initial"], omitted["initial"])
            self.assertEqual(factual["workload_hash"], omitted["workload_hash"])
            self.assertEqual(factual["actions"][:8*s["t"]], omitted["actions"][:8*s["t"]])
            self.assertEqual([e for e in factual["events"] if e[0]<=s["t"]],
                             [e for e in omitted["events"] if e[0]<=s["t"]])
            if not has_payload:
                self.assertEqual(factual["events"], omitted["events"])
                self.assertEqual(factual["actions_hash"], omitted["actions_hash"])
        for s in rows:
            outstanding = [j for j in factual["jobs"] if j["owner"]==s["i"] and
                           j["release"]<=s["t"]<j["due"] and
                           (j["completion"]<0 or j["completion"]>s["t"])]
            ranked = sorted(outstanding, key=lambda j: (j["due"],j["id"]))
            self.assertEqual(s["focal"],ranked[0]["id"] if ranked else -1)

    def test_deadline_and_horizon_boundaries(self):
        from runner import result
        # Two releases with 60 elapsed actions and two at the end of the shift.
        jobs = [dict(release=r,due=d,completion=c) for r,d,c in
                [(0,60,60),(0,60,61),(440,500,500),(440,500,-1),(441,501,499)]]
        stats = result(dict(jobs=jobs, events=[0]*4, slots=[]))
        self.assertEqual((stats["on"],stats["due"],stats["volume"]), (2,4,4))

    def test_peak_independent_of_controller(self):
        a,b = [simulate(13780, "new", "peak", c, "masked") for c in ("original","second")]
        self.assertEqual(a["initial"],b["initial"])
        self.assertEqual(a["workload_hash"],b["workload_hash"])
        self.assertEqual(len(a["jobs"]),42)
        self.assertEqual(len({j["shelf"] for j in a["jobs"]}),42)
        self.assertTrue(a["actions_hash"] != b["actions_hash"])
        self.assertTrue(all(s["received"]==0 for s in a["slots"]+b["slots"]))


if __name__=="__main__":
    unittest.main()
