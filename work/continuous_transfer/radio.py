"""Pre-action native-sensor diagnostic and conditional randomized-response radio."""

from math import exp

import numpy as np


BLANK = -1
N_ROBOTS = 4
SLOTS = (0, 100, 200, 300, 400)
EPSILON_PER_SLOT = 4.0
TTL = 8


def retain_probability(k):
    """Probability of the truthful symbol among k public symbols, including blank."""
    return exp(EPSILON_PER_SLOT) / (exp(EPSILON_PER_SLOT) + k - 1)


def privatize(truth, catalog, retain_coin, alternate_coin):
    """Sample once per sender; copies of the resulting packet may be broadcast."""
    symbols = (BLANK,) + catalog
    if len(symbols) == 1 or retain_coin < retain_probability(len(symbols)):
        return truth
    alternatives = [code for code in symbols if code != truth]
    return alternatives[int(alternate_coin * len(alternatives))]


class Radio:
    def __init__(self, layout, seed):
        self.racks = tuple(layout.racks)
        self.indices = {coord: i for i, coord in enumerate(self.racks)}
        self.owners = tuple(layout.owners[coord] for coord in self.racks)
        self.memory = [{} for _ in range(N_ROBOTS)]
        self.slot_coins = np.random.default_rng(seed).random((len(SLOTS), N_ROBOTS, 2))
        self.observed_step = None

    def observe(self, patches, t):
        """Update owned-rack knowledge solely from each robot's own sensor patch."""
        for i, (view, _) in enumerate(patches):
            memory = self.memory[i]
            for rack in tuple(memory):
                if t - memory[rack] > TTL:
                    del memory[rack]
            for coord, positive in view.items():
                rack = self.indices[coord]
                if self.owners[rack] == i:
                    if positive:
                        memory[rack] = t
                    else:
                        memory.pop(rack, None)
        self.observed_step = t

    def _catalog(self, sender, positions):
        """Compute reportable racks from public map, ownership and pre-action poses."""
        x, y = positions[sender]
        candidates = []
        for xx in range(x - 2, x + 3):
            for yy in range(y - 2, y + 3):
                rack = self.indices.get((xx, yy))
                if rack is None or self.owners[rack] == sender:
                    continue
                owner_x, owner_y = positions[self.owners[rack]]
                dx, dy = abs(xx - owner_x), abs(yy - owner_y)
                if max(dx, dy) > 2 and dx + dy <= 16:
                    candidates.append(rack)
        return tuple(candidates)

    def slot(self, positions, carrying, patches, t):
        """After observe(), return classes, local known sets, clean/private codes, catalogs."""
        if self.observed_step != t or t not in SLOTS:
            raise ValueError("slot requires a scheduled step and fresh local observations")
        catalogs = [self._catalog(s, positions) for s in range(N_ROBOTS)]
        eligible = {self.owners[rack] for catalog in catalogs for rack in catalog}
        known = [set(mem) for mem in self.memory]
        classes = [
            0 if carrying[i] or i not in eligible else (1 if known[i] else 2)
            for i in range(N_ROBOTS)
        ]
        clean, private = [], []
        for s, (catalog, coins) in enumerate(zip(catalogs, self.slot_coins[SLOTS.index(t)])):
            view, _ = patches[s]
            def distance_priority(rack):
                coord = self.racks[rack]
                owner_x, owner_y = positions[self.owners[rack]]
                return abs(coord[0] - owner_x) + abs(coord[1] - owner_y), coord
            positives = (rack for rack in catalog if view.get(self.racks[rack], False))
            truth = min(positives, key=distance_priority, default=BLANK)
            clean.append(truth)
            private.append(privatize(truth, catalog, *coins))
        return classes, known, clean, private, catalogs
