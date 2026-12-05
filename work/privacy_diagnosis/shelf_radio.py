"""Fixed-clock categorical shelf reports on the common public rack alphabet.

At each sparse release the sender chooses a single fresh, foreign-owned rack
or blank from its own observations. True negatives erase stale sightings.
The four reported counts of symbols are sender-level, before broadcast fanout.
For the dense clean reference a single broadcast packet can carry several rack
coordinates. For all other arms there is at most one nonblank per broadcast.
Diagnostic counters are stored only by the evaluator; robots see decoded sets.
"""
import math

import numpy as np


HORIZON = 500
EPSILON = 20.0
DELTA = 1e-5
N_AGENTS = 4


class ShelfRadio:
    def __init__(self, name, mechanism_seed, layout, releases):
        if name not in {"rr", "gaussian", "clean_slot", "clean_dense", "masked", "scramble"}:
            raise ValueError(f"Unknown shelf radio {name}")
        if not isinstance(releases, (int, np.integer)) or not 1 <= releases <= HORIZON:
            raise ValueError("releases must be an integer in [1, 500]")
        self.name = name
        self.racks = tuple(map(tuple, layout.racks))
        self.owners = layout.owners
        self.index = {p: i for i, p in enumerate(self.racks)}
        self.blank = len(self.racks)
        if self.blank < 2 or len(self.index) != len(self.racks):
            raise ValueError("Need at least two distinct public racks")
        self.alphabet = self.blank + 1
        self.slots = frozenset(j * HORIZON // releases for j in range(releases))
        self.epsilon_slot = EPSILON / releases
        self.p_truth = 1.0 / (1.0 + self.blank * math.exp(-self.epsilon_slot))
        log_delta = math.log(1.0 / DELTA)
        self.rho = (EPSILON / (math.sqrt(log_delta + EPSILON) + math.sqrt(log_delta)))**2
        self.sigma = math.sqrt(releases / self.rho)
        rr_seed, scramble_seed = np.random.SeedSequence(mechanism_seed).spawn(2)
        self.rng = np.random.default_rng(rr_seed)
        self.derangement = np.arange(self.blank)
        if name == "scramble":
            permutation_rng = np.random.default_rng(scramble_seed)
            while True:
                self.derangement = permutation_rng.permutation(self.blank)
                if np.all(self.derangement != np.arange(self.blank)):
                    break
        self.memory = [{} for _ in range(N_AGENTS)]
        self.next_step = 0

    def _observe(self, patches, t):
        for sender, (view, _) in enumerate(patches):
            memory = self.memory[sender]
            for p in list(memory):
                if t - memory[p] > 8:
                    del memory[p]
            for p, positive in view.items():
                if positive and self.owners[p] != sender:
                    memory[p] = t
                else:
                    memory.pop(p, None)

    def _encode(self):
        def freshest(memory):
            if not memory:
                return self.blank
            # Coordinate tuple order defines ties, independently of rack-list order.
            p = min(memory, key=lambda rack: (-memory[rack], rack))
            return self.index[p]
        return np.array([freshest(memory) for memory in self.memory], dtype=np.int64)

    def _release(self, truth):
        if self.name in {"rr", "scramble"}:
            correct = self.rng.random(len(truth)) < self.p_truth
            alternatives = self.rng.integers(self.alphabet - 1, size=len(truth))
            result = np.where(correct, truth, alternatives + (alternatives >= truth))
            if self.name == "scramble":
                keep = result != self.blank
                result[keep] = self.derangement[result[keep]]
            return result
        if self.name == "gaussian":
            scores = self.rng.normal(0.0, self.sigma, size=(len(truth), self.alphabet))
            scores[np.arange(len(truth)), truth] += 1.0
            return scores.argmax(axis=1)
        return truth.copy()

    def step(self, patches, t):
        if t != self.next_step or not 0 <= t < HORIZON or len(patches) != N_AGENTS:
            raise ValueError("Each episode must supply the four local patches once per step in order")
        self.next_step += 1
        metrics = dict(broadcasts=0,nonblank=0,semantic_hits=0,genuine_nonblank=0,admitted=0)
        if self.name == "masked":
            return [set() for _ in patches], metrics
        if self.name == "clean_dense":
            sent = [{p for p, positive in view.items() if positive} for view, _ in patches]
            count = sum(map(len, sent))
            metrics.update(nonblank=count, genuine_nonblank=count, semantic_hits=count)
        else:
            self._observe(patches, t)
            if t not in self.slots:
                return [set() for _ in patches], metrics
            truth = self._encode()
            released = self._release(truth)
            nonblank = released != self.blank
            valid = truth != self.blank
            metrics.update(nonblank=int(nonblank.sum()), genuine_nonblank=int(valid.sum()),
                           semantic_hits=int(np.sum(valid & (released==truth))))
            sent = [{self.racks[s]} if s != self.blank else set() for s in released]
        metrics.update(broadcasts=N_AGENTS, admitted=N_AGENTS*(N_AGENTS-1)//2)
        received = [set().union(*(values for j,values in enumerate(sent) if j!=i))
                    for i in range(N_AGENTS)]
        return received, metrics
