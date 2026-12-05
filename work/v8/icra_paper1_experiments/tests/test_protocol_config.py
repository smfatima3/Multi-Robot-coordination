from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    with (ROOT / 'configs' / name).open(encoding='utf-8') as handle:
        return yaml.safe_load(handle)


def test_phase_b_confirmatory_seeds_are_disjoint_from_phase_a_calibration():
    a = set(int(x) for x in load('phase_a.yaml')['screening_seeds'])
    b_doc = load('phase_b.yaml')
    b = set(int(x) for x in b_doc['critical_seeds']) | set(int(x) for x in b_doc['frontier_seeds'])
    assert a.isdisjoint(b)


def test_phase_c_uses_only_frozen_phase_b_frontier_seeds():
    b = set(int(x) for x in load('phase_b.yaml')['frontier_seeds'])
    c = set(int(x) for x in load('phase_c.yaml')['seeds'])
    assert c.issubset(b)


def test_critical_epsilon_is_on_frontier():
    b = load('phase_b.yaml')
    assert float(b['critical_epsilon_window']) in {float(x) for x in b['epsilon_window_values']}
