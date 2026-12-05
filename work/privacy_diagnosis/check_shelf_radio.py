"""Independent channel validation on synthetic local patches; no simulator outcomes."""
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from shelf_radio import DELTA, EPSILON, HORIZON, ShelfRadio


def check():
    racks = [(2,1),(1,0),(4,2),(3,1)]
    layout = SimpleNamespace(racks=racks,owners=dict(zip(racks,range(4))))
    def patches(view=None):
        return [(view or {},set()),({},set()),({},set()),({},set())]
    clean = ShelfRadio("clean_slot",82,layout,500)
    recv, met = clean.step(patches({racks[0]:True,racks[1]:True,racks[3]:True}),0)
    assert recv == [set(),{racks[1]},{racks[1]},{racks[1]}]
    assert met == dict(broadcasts=4,nonblank=1,semantic_hits=1,genuine_nonblank=1,admitted=6)
    recv, _ = clean.step(patches({racks[1]:False}),1)
    assert recv[1] == {racks[3]}
    for t in range(2,9):
        recv,_=clean.step(patches(),t)
        assert recv[2] == {racks[3]}
    recv,met=clean.step(patches(),9)
    assert not any(recv) and met["genuine_nonblank"] == 0
    dense = ShelfRadio("clean_dense",83,layout,5)
    recv,met=dense.step(patches({racks[0]:True,racks[1]:True}),0)
    assert recv[0] == set() and all(r==set(racks[:2]) for r in recv[1:])
    assert met["semantic_hits"] == 2 and met["broadcasts"] == 4
    masked = ShelfRadio("masked",83,layout,5)
    recv,met=masked.step(patches({racks[0]:True,racks[1]:True}),0)
    assert not any(recv) and sum(met.values()) == 0
    counts = {}
    for w in [2,5,10,500]:
        radio = ShelfRadio("rr",1000+w,layout,w)
        gauss = ShelfRadio("gaussian",1000+w,layout,w)
        assert radio.slots == {t for t in range(HORIZON) if t in [500*i//w for i in range(w)]}
        assert math.isclose(w*math.log(radio.p_truth/((1-radio.p_truth)/(radio.alphabet-1))),EPSILON,rel_tol=1e-10)
        rho = w/gauss.sigma**2
        assert math.isclose(rho+2*math.sqrt(rho*math.log(1/DELTA)),EPSILON)
        sends = 0
        for t in range(HORIZON):
            _, row = radio.step(patches(),t)
            sends += row["broadcasts"]
            assert row["admitted"] == 6*int(t in radio.slots) and row["genuine_nonblank"] == 0
        assert sends == 4*w
        counts[str(w)] = {"packets_per_sender":w,"rr_epsilon_episode":EPSILON,
                          "gaussian_sigma":gauss.sigma,"gaussian_rho_episode":rho}
    rr = ShelfRadio("rr",20261203,layout,5)
    scrambled = ShelfRadio("scramble",20261203,layout,5)
    gauss = ShelfRadio("gaussian",20261203,layout,5)
    gaussian_expected = quad(lambda z: math.exp(-z*z/2)/math.sqrt(2*math.pi)
                             * ndtr(z+1/gauss.sigma)**(gauss.alphabet-1),-12,12,epsabs=1e-12)[0]
    trials = 100000
    for truth in range(rr.alphabet):
        bits = np.full(trials,truth)
        observed = rr._release(bits)
        permuted = scrambled._release(bits)
        remapping = np.r_[scrambled.derangement,rr.blank]
        np.testing.assert_array_equal(permuted,remapping[observed])
        for radio, samples, prob in [(rr,observed,rr.p_truth),(gauss,gauss._release(bits),gaussian_expected)]:
            reference = np.full(radio.alphabet, (1-prob)/(radio.alphabet-1))
            reference[truth] = prob
            frequency = np.bincount(samples,minlength=radio.alphabet)/trials
            assert np.all(np.abs(frequency-reference) < 6*np.sqrt(reference*(1-reference)/trials))
    script = Path(__file__).with_name("shelf_radio.py")
    return {"module_sha256":hashlib.sha256(script.read_bytes()).hexdigest(),"budgets":counts,
            "distribution_check":{"alphabet":rr.alphabet,"W":5,"draws_per_input":trials,
                                  "rr_exact_match_probability":rr.p_truth,"gaussian_exact_match_probability":gaussian_expected,
                                  "per_input_output_frequency_tolerance":"6 marginal binomial standard errors"},
            "verified":"Finite clock, sequential budget, no self-broadcast, positive/negative updates, age boundary, deterministic ties, blank, masked/dense controls, common random numbers and post-release derangement."}


if __name__ == "__main__":
    assert __debug__
    result = check()
    Path(__file__).with_name("shelf_radio_checks.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2))
