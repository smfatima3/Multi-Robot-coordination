"""Boundary tests for visibility logs, assignment, staleness, fallback and randomization."""
import unittest
import numpy as np
from policy import public,sense,rules,encode,choose,N

class TestPolicy(unittest.TestCase):
    def test_no_exposure(self):
        truth=np.ones(N,dtype=int)
        c,a,o=rules(5,[],truth)
        self.assertEqual(a['route'],a['masked'])
        self.assertTrue(all(q[6]==0 for q in o['meta']))
        for arm in ('fixed','route','recent'):
            np.testing.assert_equal(sorted(q[0] for q in o['radio'][arm]),list(range(N)))
            self.assertTrue(all(z[1]==-1 and z[3]==-1 for z in o['radio'][arm]))

    def test_different_labels_same_contacts(self):
        events=[(50+2*i,i,(i+1)%N,i%2) for i in range(N)]
        a=rules(65,events,np.zeros(N,dtype=int))
        b=rules(65,events,np.ones(N,dtype=int))
        np.testing.assert_array_equal(a[0],b[0])
        for name in a[2]['radio']:
            np.testing.assert_array_equal(np.array(a[2]['radio'][name])[:,:3],np.array(b[2]['radio'][name])[:,:3])
        np.testing.assert_array_equal(np.array(a[2]['meta'])[:,6],np.array(b[2]['meta'])[:,6])
        for name in ('fixed','recent','route'):
            self.assertTrue(all(z[0]!=i for z,i in zip(a[2]['radio'][name],a[0])))

    def test_version_and_explicit_negative(self):
        events=[(1,i,i,1) for i in range(N)]
        seen=False
        for seed in range(50):
            x=sense(seed,events,np.ones(N,dtype=int))
            for i in range(N):
                if x[1][i]>1 and x[3][i,i]==1:
                    self.assertEqual(x[2][i,i],0)
                    self.assertEqual(x[4][i,i],0)
                    seen=True
        self.assertTrue(seen)

    def test_packet(self):
        for z in (-1,0,1):
            self.assertEqual(encode(z,0.,.75),z)
            self.assertEqual({encode(z,.999,.1),encode(z,.999,.7)}, {-1,0,1}-{z})
        np.testing.assert_array_equal(choose(np.array([0,1,0]),np.array([-1,0,1])),[0,0,1])

    def test_reject_late_view(self):
        with self.assertRaises(AssertionError):public(1,[(297,1,0,0)])

if __name__=='__main__':unittest.main()
