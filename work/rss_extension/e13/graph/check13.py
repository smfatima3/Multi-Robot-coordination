"""Independent decision audit, endpoint counts, and selected reference reruns."""
from run13 import (HERE, OLD, N, ARMS, BASE, COUNT, SOURCE, COMPARISONS, Map,
                   freeze, write_once, choose, t)
from score13 import read_archive
import gzip, json
from itertools import product
from collections import Counter
from math import isclose


def expected(arm, local, old, report):
    _, geo, raw, _, private = report
    if local in (0, 1) and arm not in ('D', 'R0'):
        return local
    message = raw if arm == 'C' else private
    if arm != 'M' and geo > 0 and message != -1:
        return message
    return old if local == -1 else local


def exhaustive():
    n = 0
    for args in product(ARMS, (-1, 0, 1), (0, 1), (-1, 2, 30), (-1, 0, 1), (-1, 0, 1)):
        a, local, old, geo, raw, packet = args
        report = (0, geo, raw, -1 if raw == -1 else 30, packet)
        assert choose(a, local, old, report) == expected(a, local, old, report)
        n += 1
    return n


def reference(g, x):
    old = t.run(g, x['seed'])
    for k in ('area', 'seed', 'patrol_orders', 'orders', 'pairs', 'at', 'own',
              'truth', 'record', 'group', 'own_opportunity'):
        assert json.loads(json.dumps(old[k])) == x[k]
    for a, baseline in (('M', 'masked'), ('D', 'private'), ('R0', 'recency')):
        pattern = x['patterns'][a]
        for i, row in enumerate(old['arms'][baseline]):
            assert int(pattern[i]) == row[5]
            assert x['episodes'][pattern][0][i] == row[6:12]
            assert x['reports'][SOURCE[a]][i][:4] == row[:4]
            if a != 'M':
                assert x['reports'][SOURCE[a]][i][4] == row[4]
    # Re-simulate the other policies separately, bypassing the choice-vector cache.
    for a in ('P', 'R', 'F', 'C'):
        pattern = x['patterns'][a]
        rows = t.deliver(g, x['at'], x['pairs'], [g.sink[j] for j in x['orders']],
                         list(map(int, pattern)), x['truth'])
        events, codes = x['episodes'][pattern]
        for i, row in enumerate(rows):
            assert row[:6] == events[i]
            dist = [min(sum((u-v)**2 for u, v in zip(g.xy[node], g.xy[goal])) for node in row[6:])
                    for goal in x['pairs'][i]]
            assert int(codes[i]) == int(dist[0] >= dist[1]) + int(dist[0] > dist[1])


def audit(g, rows, layout):
    totals = Counter()
    for x in rows:
        assert len(set(x['patrol_orders'] + x['orders'])) == 2*N
        assert len(set(x['at'])) == N
        assert set(x['patterns']) == set(ARMS)
        assert set(x['patterns'].values()) == set(x['episodes'])
        for reports in x['reports'].values():
            assert sorted(q[0] for q in reports) == list(range(N))
        radio = t.stream(x['seed'], 'radio')
        coins = [(radio.random(), radio.random()) for _ in range(N)]
        for i in range(N):
            u, v = x['pairs'][i]
            assert u == g.src[x['orders'][i]] and v in g.src and u != v
            own, age = x['own'][i]
            assert (own == -1) == (age == -1)
            assert age < 0 or 2 <= x['own_opportunity'][i] <= age <= 30
            for reports in x['reports'].values():
                sender, geo, value, age, private = reports[i]
                assert sender != i and (age == -1) == (value == -1)
                assert age == -1 or 2 <= geo <= age <= 30
                assert private == t.rr(value, coins[sender])
            label = ('local' if own >= 0 else
                     'peer' if x['reports']['main'][i][1] >= 0 else 'none')
            assert label == x['group'][i]
            for a, pattern in x['patterns'].items():
                assert int(pattern[i]) == expected(a, own, x['record'][i], x['reports'][SOURCE[a]][i])
                delivery = x['episodes'][pattern][0][i][2]
                assert -1 <= delivery <= 100
                for s in (label, 'all'):
                    totals[s, a, 'orders'] += 1
                    totals[s, a, 'timely'] += 0 <= delivery <= 55
                    totals[s, a, 'served'] += delivery != -1
                    totals[s, a, 'first_correct'] += int(pattern[i]) == x['truth'][i]
    for c in COMPARISONS:
        a, b = c.split('-')
        for s in ('local', 'peer', 'none', 'all'):
            orders = layout['paired'][c][s]['orders']
            for arm in (a, b):
                assert totals[s, arm, 'orders'] == orders
                for k in ('timely', 'served', 'first_correct'):
                    assert totals[s, arm, k] == layout['policies'][arm][s][k]
            pp = 100 * (totals[s, a, 'timely'] - totals[s, b, 'timely']) / orders
            assert isclose(pp, layout['pointwise'][c][s][0], abs_tol=1e-10)
        volume = (totals['all', a, 'served'] - totals['all', b, 'served']) / (N * COUNT)
        assert isclose(volume, layout['pointwise'][c]['volume'][0], abs_tol=1e-10)


def main():
    maps = [Map(a, False) for a in range(2)]
    lock, digest, rows = read_archive()
    assert freeze(maps) == lock
    results = json.loads((HERE / 'results.json').read_bytes())
    assert results['uncompressed_sha256'] == digest
    old = set()
    for name in ('paired', 'development'):
        with gzip.open(OLD / 'graph' / (name+'.jsonl.gz')) as f:
            old.update(json.loads(line)['seed'] for line in f)
    assert len(set(x['seed'] for x in rows)) == 2*COUNT
    assert old.isdisjoint(x['seed'] for x in rows)
    samples = []
    for area, g in enumerate(maps):
        subset = [x for x in rows if x['area'] == area]
        audit(g, subset, results['layouts'][str(area)])
        for start in (0, 1, COUNT//2, COUNT-1):
            reference(g, subset[start])
            samples.append(BASE[area]+start)
    for c in COMPARISONS:
        for k in results['pointwise'][c]:
            equal = sum(l['pointwise'][c][k][0] for l in results['layouts'].values())/2
            assert isclose(equal, results['pointwise'][c][k][0], abs_tol=1e-10)
    checks = dict(protocol_sha256=lock, uncompressed_sha256=digest, receiver_cases=exhaustive(),
                  unique_disjoint_from_previous_graph_starts=len(rows), prior_starts_checked=len(old),
                  independent_decisions=N*len(rows)*len(ARMS),
                  reference_starts=samples, policies_verified_on_reference_starts=list(ARMS),
                  all_endpoint_counts_and_layout_estimates_verified=True)
    write_once(HERE/'checks.json', (json.dumps(checks, indent=2)+'\n').encode())
    print(checks)


if __name__ == '__main__':
    main()
