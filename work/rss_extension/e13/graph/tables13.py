"""Render paired counts and estimates from the archived graph runs."""
from score13 import read_archive
from run13 import HERE, ARMS, COMPARISONS, write_once
import json


def interval(values, digits=2):
    mid, lo, hi = values
    if digits == 2 and any(0 < abs(q) < .005 for q in values):
        digits = 4
    return f'{mid:+.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]'.replace('-', '−')


def main():
    r = json.loads((HERE/'results.json').read_bytes())
    lock, digest, rows = read_archive()
    assert lock == r['protocol_sha256'] and digest == r['uncompressed_sha256']
    layouts = list(r['layouts'].values())
    out = ['# E13 graph estimates', '',
           '[Methods](plan.md) · [Interpretation and policy names](README.md) · [All numerical results](results.json)', '',
           '## Primary sensitivity analysis', '',
           'P minus M, equal graph weights. The four intervals give nominal simultaneous 95% coverage by Bonferroni adjustment.', '',
           '| Outcome | Estimate [interval] | Criterion met |', '|---|---:|:---:|']
    for s, ci in r['P-M_simultaneous'].items():
        units = 'deliveries per carrier' if s == 'volume' else 'percentage points'
        out.append(f"| {s.capitalize()} ({units}) | {interval(ci, 4 if s=='volume' else 2)} | {'Yes' if r['criteria'][s] else 'No'} |")
    out += ['', '## Deadlines and contributing starts', '',
            'Switches count starts with at least one changed deadline outcome under P versus M. The seven policy columns count arrivals by 55 s.', '',
            '| Graph | Group | Starts | Switches | Orders | M | D | P | R | R0 | F | C |', '|---|---|'+'---:|'*10]
    names = ('Standard', 'Bottleneck')
    for name, layout in zip(names, layouts):
        for s in ('peer', 'local', 'none', 'all'):
            pair = layout['paired']['P-M'][s]
            board = [pair[k] for k in ('starts', 'switched_starts', 'orders')]
            board.extend(layout['policies'][a][s]['timely'] for a in ARMS)
            out.append(f'| {name} | {s} | ' + ' | '.join(f'{v:,}' for v in board)+' |')
    out += ['', '## Effects by comparison', '',
            'These exploratory 95% intervals are pointwise. Deadline effects and interactions are in percentage points. Interaction is peer minus local. Volume counts arrivals by 100 s per carrier. Each contrast subtracts the second policy from the first. Groups always use the main assignment.', '']
    for name, entry in zip(['Equal graph weights', *names], [r, *layouts]):
        out += [f'### {name}', '',
                '| Policies | All | Peer | Local | None | Interaction | Volume |',
                '|---|---:|---:|---:|---:|---:|---:|']
        for c in COMPARISONS:
            p = entry['pointwise'][c]
            vals = [interval(p[s]) for s in ('all', 'peer', 'local', 'none', 'interaction')] + [interval(p['volume'], 4)]
            out.append('| '+c.replace('-', '−')+' | '+' | '.join(vals)+' |')
        out.append('')
    out += ['## First choices and deadlines', '',
            'Counts pooled across both graphs for interpretation. Corrected and spoiled count first-choice changes in opposite directions. The last two columns count deadline transitions on orders whose own first choices remained identical.', '',
            '| Policies | Group | Orders | Corrected | Spoiled | Gains | Losses | Gains, same choice | Losses, same choice |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in ('P-M', 'D-M', 'P-D', 'P-R'):
        for s in ('all', 'peer', 'local', 'none'):
            vals = [sum(l['paired'][c][s][k] for l in layouts)
                    for k in ('orders', 'corrected', 'spoiled', 'gains', 'losses',
                              'gains_unchanged_choice', 'losses_unchanged_choice')]
            out.append('| '+c.replace('-', '−')+' | '+s+' | '+' | '.join(f'{v:,}' for v in vals)+' |')
    out += ['', '## Timing, accuracy and volume', '',
            'Each policy covers 51,200 orders. Service time and motion costs stop at service or 100 s, whichever comes first. Recovery counts movement from an incorrect address toward the alternative. Motion accuracy is the nearest-address guess from the first 60 s of post-dispatch trajectories, sampled every 5 s. Ties and blank packets receive half credit.', '',
            '| Policy | Correct choice | On time | Served | Mean service (s) | Mean wait (s) | Recovery (m) | Motion (%) | Packet (%) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in ARMS:
        policies = [l['policies'][a]['all'] for l in layouts]
        cells = [f'{sum(p[k] for p in policies):,}' for k in ('first_correct', 'timely', 'served')]
        for k in ('capped_service_s', 'wait_s', 'recovery_m', 'motion60_pct', 'packet_pct'):
            cells.append('—' if policies[0][k] is None else f'{sum(p[k] for p in policies)/2:.2f}')
        out.append('| '+a+' | '+' | '.join(cells)+' |')
    local = [(x['own'][i][0], rep, x['truth'][i]) for x in rows
             for i, rep in enumerate(x['reports']['main']) if x['group'][i]=='local']
    eligible = [(u, rep, v) for u, rep, v in local if rep[1] >= 0 and rep[4] >= 0]
    disagreed = [(u, rep, v) for u, rep, v in eligible if u != rep[4]]
    assert len(disagreed) == sum(l['paired']['P-D']['local']['changed'] for l in layouts)
    out += ['', '## Descriptive audit of conflicts', '',
            f'Among {len(local):,} successful personal reads, {len(eligible):,} coincided with a public peer opportunity and a nonblank private packet. On these same orders the personal read was correct {sum(u==v for u,_,v in eligible):,} times and the private packet was correct {sum(rep[4]==v for _,rep,v in eligible):,} times. They disagreed {len(disagreed):,} times. The trigger categories below describe the recorded symbol transformation, without attributing the fleet outcome to individual orders.', '',
            '| Conflicting packet | Local correct | Packet correct |',
            '|---|---:|---:|']
    for name, pred in (('Peer address retained', lambda r:r[2]==r[4]),
                       ('Peer address flipped', lambda r:r[2]>=0 and r[2]!=r[4]),
                       ('Blank randomized to an address', lambda r:r[2]<0)):
        subset = [(u, v) for u, rep, v in disagreed if pred(rep)]
        out.append(f'| {name} | {sum(u==v for u,v in subset)} | {sum(u!=v for u,v in subset)} |')
    write_once(HERE/'tables.md', ('\n'.join(out)+'\n').encode())


if __name__ == '__main__':
    main()
