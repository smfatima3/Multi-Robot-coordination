import numpy as np

from icra_privacy.contexts import extract_agent_context


def fake_obs(location=(5, 7)):
    sensors = []
    for _ in range(25):
        sensors.append({"has_agent": 0, "has_shelf": 0, "shelf_requested": 0, "direction": 0})
    sensors[0] = {"has_agent": 1, "has_shelf": 1, "shelf_requested": 1, "direction": 2}
    return {
        "self": {
            "location": np.array(location),
            "carrying_shelf": 0,
            "direction": 1,
            "on_highway": 1,
        },
        "sensors": tuple(sensors),
    }


def test_context_dimensions_are_fixed():
    row = extract_agent_context(fake_obs(), 0.5, grid_shape=(10, 20))
    assert row["global"].shape == (8,)
    assert row["zone"].shape == (12,)
    assert row["individual"].shape == (8,)


def test_raw_coordinates_are_normalized_by_public_grid_shape():
    row = extract_agent_context(fake_obs(location=(19, 9)), 0.5, grid_shape=(10, 20))
    np.testing.assert_allclose(row["individual"][:2], np.array([1.0, 1.0], dtype=np.float32))
