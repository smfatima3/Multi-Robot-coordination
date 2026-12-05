from experiments.common import simplex_allocations


def test_simplex():
    rows = simplex_allocations(0.1, 0.1)
    assert rows
    for row in rows:
        assert abs(sum(row.values()) - 1.0) < 1e-8
        assert min(row.values()) >= 0.1 - 1e-8
