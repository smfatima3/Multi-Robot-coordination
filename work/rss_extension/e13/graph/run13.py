"""E13. Replay matched graph fleets on new demand using the E12 engine."""
import gzip, hashlib, json, sys, time
from size import HERE, OLD, size
sys.path.insert(0, str(OLD / 'graph'))
from network import Map, N  # sets numerical libraries to one thread before scipy
import trial as t

BASE = (97130000, 97140000)
COUNT = 1280
ARMS = ('M', 'D', 'P', 'R', 'R0', 'F', 'C')
SOURCE = dict(M='main', D='main', P='main', C='main', F='fixed', R='recent', R0='recent')
COMPARISONS = 'P-M D-M P-D P-R P-F C-M P-C R-R0 D-R0 R-M F-M'.split()
BOOT_SEED, REPS, BATCH = 97135031, 20000, 250
RANGE = range(N)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compact(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def write_once(path, raw, compressed=False):
    if path.exists():
        data = path.read_bytes()
        assert (gzip.decompress(data) if compressed else data) == raw, path
    else:
        temp = path.with_name(path.name + '.tmp')
        temp.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0) if compressed else raw)
        temp.replace(path)


def freeze(maps):
    def digest(path):
        return sha(path.read_bytes().replace(b'\r\n', b'\n'))

    assert __debug__ and N == 20 and t.DUE == 55 and t.END == 100
    assert all(g.delta == 1 and len(g.src) == 500 for g in maps)
    assert size() == json.loads((HERE / 'size.json').read_bytes())
    assert COUNT == size()['per_graph']
    e12 = OLD / 'graph'
    old = json.loads((e12 / 'protocol.json').read_bytes())
    code = {k: digest(e12 / k) for k in ('network.py', 'trial.py', 'fetch.py')}
    assert all(old['code'][k] == h for k, h in code.items())
    inputs = {k: h for g in maps for k, h in g.files.items()}
    assert len(inputs) == 6 and all(old['inputs'][k] == h for k, h in inputs.items())
    own = {k: digest(HERE / k) for k in ('plan.md', 'size.py', 'size.json', 'run13.py')}
    lock = compact(dict(e12=code, inputs=inputs, code=own, first=BASE, count=COUNT,
                        policies=ARMS, contrasts=COMPARISONS, bootstrap=[BOOT_SEED, REPS, BATCH]))
    write_once(HERE / 'protocol.json', lock)
    return sha(lock)


def choose(arm, personal, stale, report):
    _, geo, value, _, packet = report
    if arm == 'M' or (arm in ('P', 'R', 'F', 'C') and personal != -1):
        return t.decide(personal, stale, False, -1)
    return t.decide(personal, stale, geo >= 0, value if arm == 'C' else packet)


def observers(g, results, pairs):
    # 0 for the first address, 2 for the second, 1 for a tie.
    def code(row, a, b):
        x, y = g.xy[a]
        u, v = g.xy[b]
        path = [g.xy[node] for node in row[6:]]
        assert len(path) == 13
        left = min((x-i)**2 + (y-j)**2 for i, j in path)
        right = min((u-i)**2 + (v-j)**2 for i, j in path)
        return '0' if left < right else '2' if left > right else '1'
    return ''.join(code(row, *pair) for row, pair in zip(results, pairs))


def run(g, seed, key):
    warm, jobs, pairs = t.inputs(g, seed)
    trace = t.patrol(g, warm)
    contacts = t.opportunities(g, trace, pairs)
    senders = dict(main=t.allocate(contacts), recent=t.allocate(contacts, True),
                   fixed=list(range(1, N)) + [0])
    state = t.history(seed)
    truth = [p[-1] for p in state]
    record = [p[0] for p in state]
    readings = t.sense(contacts, state, seed)
    rng = t.stream(seed, 'radio')
    coins = [(rng.random(), rng.random()) for _ in RANGE]
    own = [readings[i][i] for i in RANGE]
    group = ['local' if own[i][0] != -1 else
             'peer' if contacts[i][senders['main'][i]] else 'none' for i in RANGE]
    reports = {}
    for match, tx in senders.items():
        assert sorted(tx) == list(RANGE) and all(i != s for i, s in enumerate(tx))
        reports[match] = []
        for i, s in enumerate(tx):
            value, age = readings[i][s]
            geo = t.WARM - contacts[i][s][-1] if contacts[i][s] else -1
            reports[match].append([s, geo, value, age, t.rr(value, coins[s])])

    patterns, episodes = {}, {}
    for arm in ARMS:
        choices = [choose(arm, own[i][0], record[i], reports[SOURCE[arm]][i]) for i in RANGE]
        assert set(choices) <= {0, 1}
        pattern = ''.join(map(str, choices))
        patterns[arm] = pattern
        if pattern not in episodes:
            out = t.deliver(g, trace[-1], pairs, [g.sink[j] for j in jobs], choices, truth)
            events = [list(map(int, row[:6])) for row in out]
            assert events == [row[:6] for row in out]
            episodes[pattern] = [events, observers(g, out, pairs)]
    for i in RANGE:
        assert patterns['P'][i] == patterns['M' if group[i] == 'local' else 'D'][i]
    return dict(lock=key, area=g.area, seed=seed, patrol_orders=warm, orders=jobs, pairs=pairs,
                at=trace[-1], own=own, truth=truth, record=record, group=group,
                own_opportunity=[t.WARM-contacts[i][i][-1] if contacts[i][i] else -1 for i in RANGE],
                reports=reports, patterns=patterns, episodes=episodes)


def main():
    start = time.monotonic()
    maps = [Map(a, False) for a in (0, 1)]
    key = freeze(maps)
    print('protocol', key, flush=True)
    if '--freeze' in sys.argv:
        return
    archive = bytearray()
    for g in maps:
        for i in range(COUNT):
            archive.extend(compact(run(g, BASE[g.area] + i, key)) + b'\n')
            if (i+1) % 128 == 0:
                print('area', g.area, 'starts', i+1, 'elapsed', round(time.monotonic()-start), flush=True)
    write_once(HERE / 'paired.jsonl.gz', bytes(archive), compressed=True)
    print('verified uncompressed sha256', sha(archive))


if __name__ == '__main__':
    main()
