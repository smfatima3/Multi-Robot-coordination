"""Independent streaming check of the native E13 archive. No simulator imports."""
import gzip
import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
ARMS = ('masked', 'priority', 'route', 'recent', 'fixed', 'clean', 'old_recent')
GROUPS = ('none', 'peer', 'local')
BOTS = set(range(20))


def verify(row, count):
    arms, meta, radio = row['arms'], row['meta'], row['radio']
    assert set(arms) == set(ARMS) and set(radio) == {'route', 'fixed', 'recent'}
    assert row['n'] == len(meta) == 20 and {m[0] for m in meta} == BOTS
    assert all(len(r) == 20 and {z[0] for z in r} == BOTS for r in radio.values())
    pods = [p[0] for p in row['coords']]
    stations = {s[0] for s in row['stations']}
    assert len(set(pods)) == len(pods) == 40 and len(stations) == 4
    assert all(len(arm['jobs']) == 20 and arm['collisions'] == 0 for arm in arms.values())
    last, views, reads = {}, {}, {}
    noise = np.random.default_rng([row['seed'], 3])
    hits = 0
    for t, bot, i, side in row['visible']:
        assert 0 < t <= 296 and bot in BOTS and i in BOTS and side in (0, 1)
        last[i, bot] = t
        prev, success = views.get((i, bot, side), (-9, False))
        if prev + 1 != t:
            success = noise.random() >= .1
        views[i, bot, side] = (t, success)
        if success:
            hits += 1
            reads.setdefault((i, bot, t), side)
    assert row['reads'] == hits and row['counts'][4] == len(row['visible'])
    newest = {(i, b): t for i, b, t in reads}
    u, v = np.random.default_rng([row['seed'], 4]).random((2, 20))
    for i, (carrier, old, flip, contact, stamp, own, group, positive) in enumerate(meta):
        truth = arms['masked']['jobs'][i][4]
        assert truth in (0, 1) and (flip == -1000 or -899 <= flip <= 300)
        assert old == (truth ^ (flip != -1000))

        def scan(bot, opportunity, tick, value, present):
            assert opportunity == last.get((i, bot), -1) and tick == newest.get((i, bot), -1)
            if tick < 0:
                assert value == present == -1
            else:
                assert value == (old if tick < flip else truth)
                assert present == int(reads[i, bot, tick] == value)

        scan(carrier, contact, stamp, own, positive)
        assert group == (2 if own >= 0 else int(radio['route'][i][1] >= 0))
        assert radio['fixed'][i][0] == (carrier + 1) % 20
        baseline = own if own >= 0 else old
        expected = {'masked': baseline}
        for name, entries in radio.items():
            sender, seen, t, value, packet, present = entries[i]
            assert sender != carrier
            scan(sender, seen, t, value, present)
            other = sorted({-1, 0, 1} - {value})
            assert packet == (value if u[i] < 1 / (1 + 2 * math.exp(-2)) else other[int(v[i] >= .5)])
            original = packet if seen >= 0 and packet >= 0 else baseline
            expected['priority' if name == 'route' else name] = own if own >= 0 else original
            if name == 'route':
                expected['route'] = original
                expected['clean'] = value if own < 0 and value >= 0 else baseline
            elif name == 'recent':
                expected['old_recent'] = original
        assert expected['priority'] == expected['masked' if group == 2 else 'route']
        count['all'] += 1
        count[GROUPS[group]] += 1
        for name, arm in arms.items():
            j = arm['jobs'][i]
            assert len(j) == 17 and j[:8] == [20+i, carrier, *pods[2*i:2*i+2], truth, expected[name], 150, 270]
            clock = [j[k] for k in (8, 14, 9, 15, 10, 11)]
            assert all(t == -1 or 150 <= t <= 300 for t in clock)
            assert all(b == -1 or 150 <= a <= b for a, b in zip(clock, clock[1:]))
            assert (j[12] == -1 if j[10] < 0 else j[12] in stations)
            assert (j[16] < 0) == (j[9] < 0)
            count[name, 'volume'] += int(j[10] >= 0)
            if 150 <= j[10] <= 270:
                count[name, 'all'] += 1
                count[name, GROUPS[group]] += 1
    unique = {}
    for arm in arms.values():
        choices = tuple(j[5] for j in arm['jobs'])
        outcome = (arm['jobs'], arm['distance'])
        assert unique.setdefault(choices, outcome) == outcome
    assert len(unique) == row['simulations']
    count['shifts'] += len(unique)


def main():
    if not __debug__:
        raise ValueError('Assertions required')
    protocol = (ROOT / 'protocol.json').read_bytes()
    lock = json.loads(protocol)
    for name, digest in lock['files'].items():
        assert sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() == digest, name
    starts = [(m, s+i) for i in range(384) for m, s in ((3, 91330000), (4, 91340000))]
    assert sha256(json.dumps(starts, separators=(',', ':')).encode()).hexdigest() == lock['starts']
    maps = {3: Counter(), 4: Counter()}
    with gzip.open(ROOT / 'paired.jsonl.gz') as archive:
        for (m, seed), line in zip(starts, archive, strict=True):
            row = json.loads(line)
            assert (row['map'], row['seed'], row['lock']) == (m, seed, sha256(protocol).hexdigest())
            verify(row, maps[m])
    total = maps[3] + maps[4]
    print(len(starts), 'starts,', total['shifts'], 'distinct shifts')
    groups = ('all', 'peer', 'local', 'none', 'volume')
    print('Raw counts', *groups, '  |  vs masked: all peer local none interaction (pp), volume (items/robot)')
    print('Requests', *(total[g] for g in groups[:-1]))
    contrasts = {}
    for name in ARMS:
        effects = {g: sum((c[name, g] - c['masked', g]) / c['all' if g == 'volume' else g]
                          for c in maps.values()) * (.5 if g == 'volume' else 50) for g in groups}
        values = [effects[g] for g in groups[:-1]] + [effects['peer'] - effects['local'], effects['volume']]
        contrasts[name] = effects
        print(name, *(total[name, g] for g in groups), '|', *(f'{x:+.8f}' for x in values))
    for other in ('route', 'recent', 'fixed', 'masked'):
        for g in (('all', 'local') if other == 'route' else ('all',)):
            delta = contrasts['priority'][g] - contrasts[other][g]
            print(f'priority minus {other} ({g}): {delta:+.8f} pp')


if __name__ == '__main__':
    main()
