from __future__ import annotations

import numpy as np
import yaml
import pytest

pytest.importorskip("gymnasium")
from icra_privacy.env import sanitize_observations


def _raw_obs():
    return [
        {
            "self": {
                "location": [1, 2],
                "carrying_shelf": 0,
                "direction": 1,
                "on_highway": 1,
            },
            "sensors": [
                {
                    "has_agent": 1,
                    "direction": 2,
                    "local_message": np.zeros((0,), dtype=np.float32),
                    "has_shelf": 1,
                    "shelf_requested": 0,
                }
            ],
        }
    ]


def test_sanitizer_removes_only_inactive_rware_local_message():
    sanitized = sanitize_observations(_raw_obs())
    assert isinstance(sanitized, tuple)
    sensor = sanitized[0]["sensors"][0]
    assert "local_message" not in sensor
    assert sensor["has_agent"] == 1
    assert sensor["direction"] == 2
    assert sensor["has_shelf"] == 1
    assert sensor["shelf_requested"] == 0


def test_protocol_disables_rware_builtin_message_channel():
    with open("configs/base.yaml", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    assert int(cfg["environment"]["msg_bits"]) == 0
