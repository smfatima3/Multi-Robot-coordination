"""Paired bootstrap over complete fleets, with independent sampling by layout."""
from run13 import (HERE, N, ARMS, BASE, COUNT, BOOT_SEED, REPS, BATCH, COMPARISONS,
                   SOURCE, sha, write_once, t)
import gzip, json
import numpy as np

GROUPS = ('peer', 'local', 'none', 'all')
FIELDS = (*GROUPS, 'interaction', 'volume')


def read_archive():
    lock = sha((HERE / 'protocol.json').read_bytes())
    raw = gzip.decompress((HERE / 'paired.jsonl.gz').read_bytes())
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [(x['area'], x['seed']) for x in rows] == [
        (a, BASE[a]+i) for a in range(2) for i in range(COUNT)]
    assert all(x['lock'] == lock for x in rows)
    return lock, sha(raw), rows


def intervals(values, simultaneous=False):
    q = .025 / (4 if simultaneous else 1)
    assert np.isfinite(values).all()
    return [float(values[0]), *np.quantile(values[1:], [q, 1-q]).tolist()]


def summarize(values):
    return {c: {k: intervals(values[:, i, j]) for j, k in enumerate(FIELDS)}
            for i, c in enumerate(COMPARISONS)}


def stats(rows, rng):
    n = len(rows)
    group = np.array([x['group'] for x in rows])
    truth = np.array([x['truth'] for x in rows])
    masks = {s: group == s for s in GROUPS[:-1]}
    masks['all'] = np.ones_like(truth, dtype=bool)
    assert group.shape == (COUNT, N) and (sum(list(masks.values())[:-1]) == 1).all()
    arm_results, summaries, choices, timely, served = {}, {}, {}, {}, {}
    for a in ARMS:
        episodes = [x['episodes'][x['patterns'][a]] for x in rows]
        data = np.array([e[0] for e in episodes])
        assert data.shape == (n, N, 6)
        choices[a] = np.array([list(map(int, x['patterns'][a])) for x in rows])
        observed = np.array([list(map(int, e[1])) for e in episodes])
        motion = np.where(observed == 1, .5, observed == 2 * truth)
        packets = np.array([x['reports'][SOURCE[a]] for x in rows])[:, :, 2 if a == 'C' else 4]
        accuracy = np.where(packets < 0, .5, packets == truth)
        first, pickup, delivery, distance, recovery, wait = data.transpose(2, 0, 1)
        assert np.all((delivery == -1) | ((delivery >= pickup) & (pickup >= 0)))
        assert np.all((pickup == -1) | ((pickup >= first) & (first >= 0)))
        assert np.all((distance + wait) == np.where(delivery < 0, t.END, delivery))
        correct = choices[a] == truth
        assert np.all(recovery[correct] == 0) and np.all(first[correct] == pickup[correct])
        served[a] = (delivery >= 0).astype(int)
        timely[a] = served[a] * (delivery <= t.DUE)
        arm_results[a] = {}
        for s, mask in masks.items():
            arm_results[a][s] = dict(
                timely=int(timely[a][mask].sum()), served=int(served[a][mask].sum()),
                first_correct=int(correct[mask].sum()), recovered=int(((~correct) & (pickup >= 0))[mask].sum()),
                motion60_pct=float(100 * motion[mask].mean()),
                packet_pct=float(100 * accuracy[mask].mean()) if a != 'M' else None,
                recovery_m=float(recovery[mask].mean()), moved_m=float(distance[mask].mean()),
                wait_s=float(wait[mask].mean()), capped_service_s=float((distance+wait)[mask].mean()))
    # Disagreements between fleets can affect carriers whose own choices are identical.
    denominators = [mask.sum(axis=1) for mask in masks.values()]
    columns = list(denominators)
    for c in COMPARISONS:
        a, b = c.split('-')
        diff = timely[a] - timely[b]
        changed = choices[a] != choices[b]
        if c == 'P-M':
            assert np.all(~changed[~masks['peer']])
        if c == 'P-D':
            assert np.all(~changed[~masks['local']])
        summaries[c] = {}
        for s, mask in masks.items():
            columns.append((diff * mask).sum(axis=1))
            item = dict(orders=int(mask.sum()), starts=int(mask.any(axis=1).sum()),
                        switched_starts=int(((diff != 0) & mask).any(axis=1).sum()),
                        changed=int(changed[mask].sum()),
                        corrected=int(((choices[a] == truth) & changed)[mask].sum()),
                        spoiled=int(((choices[b] == truth) & changed)[mask].sum()),
                        gains=int((diff[mask] == 1).sum()), losses=int((diff[mask] == -1).sum()),
                        gains_unchanged_choice=int(((diff == 1) & ~changed)[mask].sum()),
                        losses_unchanged_choice=int(((diff == -1) & ~changed)[mask].sum()))
            assert item['changed'] == item['corrected'] + item['spoiled']
            summaries[c][s] = item
        columns.append((served[a] - served[b]).sum(axis=1))
    x = np.column_stack(columns).astype(float)
    sums = [x.sum(axis=0, keepdims=True)]
    assert REPS % BATCH == 0
    for _ in range(REPS // BATCH):
        w = rng.multinomial(n, np.full(n, 1/n), size=BATCH).astype(float)
        sums.append(w @ x)
    z = np.concatenate(sums)
    denom = z[:, :len(GROUPS)]
    assert (denom > 0).all()
    deltas = z[:, len(GROUPS):].reshape(REPS + 1, len(COMPARISONS), len(GROUPS)+1)
    rate = 100 * deltas[:, :, :-1] / denom[:, None, :]
    effects = np.concatenate((rate, rate[:, :, :1]-rate[:, :, 1:2],
                              deltas[:, :, -1:] / (n*N)), axis=2)
    return dict(policies=arm_results, paired=summaries, pointwise=summarize(effects)), effects


def calculate():
    lock, digest, rows = read_archive()
    result = dict(protocol_sha256=lock, uncompressed_sha256=digest, starts=len(rows),
                  orders_per_policy=N*len(rows), distinct_rollouts=sum(len(x['episodes']) for x in rows),
                  layouts={})
    rng = np.random.default_rng(BOOT_SEED)
    values = []
    for area in range(2):
        item, z = stats([x for x in rows if x['area'] == area], rng)
        result['layouts'][str(area)] = item
        values.append(z)
    combined = (values[0] + values[1])/2
    result['pointwise'] = summarize(combined)
    ci = {k: intervals(combined[:, COMPARISONS.index('P-M'), FIELDS.index(k)], True)
          for k in ('peer', 'local', 'interaction', 'volume')}
    result['P-M_simultaneous'] = ci
    result['criteria'] = dict(
        support=all(z['starts'] >= 30 and z['switched_starts'] > 0
                    for layout in result['layouts'].values() for label in ('peer', 'local')
                    for z in [layout['paired']['P-M'][label]]),
        peer=ci['peer'][1] > 2, local=ci['local'][1] > -2 and ci['local'][2] < 2,
        interaction=ci['interaction'][1] > 0, volume=ci['volume'][1] > -.1)
    return result


if __name__ == '__main__':
    result = calculate()
    write_once(HERE / 'results.json', (json.dumps(result, indent=2, allow_nan=False)+'\n').encode())
    print(result['P-M_simultaneous'], result['criteria'])
    for c in COMPARISONS:
        print(c, {s: [round(v, 4) for v in result['pointwise'][c][s]] for s in ('all', 'local', 'peer')})
