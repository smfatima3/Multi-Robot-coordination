"""Produce the native tables and small, outcome-stratified replay asset."""
from pathlib import Path
import sys, json, gzip, hashlib

HERE=Path(__file__).resolve().parent
NAMES={'masked':'M · Masked','priority':'P · Keep local','route':'D · Original receiver',
       'recent':'R · Recency with local priority','fixed':'F · Fixed peer with local priority',
       'clean':'C · Clean with local priority','old_recent':'R0 · Original recency'}
LABELS={'peer':'Peer opportunity, no local read','local':'Local read','interaction':'Peer minus local',
        'volume':'Items per robot by 300 s','route_all':'P − D, all','route_local':'P − D, local',
        'recent_all':'P − R, all','fixed_all':'P − F, all','masked_all':'P − M, all',
        'clean_vs_masked':'C − M, all (descriptive)'}
def fmt(value,n=2):
    return f'{value:+.{n}f}'.replace('-','−')
def ci(t,n=2):
    return fmt(t['estimate'],n)+' ['+', '.join(fmt(t[k],n) for k in ('lo','hi'))+']'

def tables(r):
    e,t=r['effects'],r['totals']
    lines=['# E13 · Native RAWSim-O results','',
      '[Study guide](README.md) · [Design](plan.md) · [Numerical results](results.json) · [Graph sensitivity](graph/tables.md)','',
      'The main comparison gives priority to a successful local read (P) versus masking (M). '
      'Service means station item removal by 270 s inclusive. Entries show percentage points except for items per robot. '
      'Each layout contributes half of the estimate. Intervals resample paired starts within each layout.','',
      '## Primary family','',
      '| P − M | East 12 × 6 | West 10 × 8 | Combined [simultaneous 95% interval] | Criterion | Met |',
      '|---|---:|---:|---:|---|:---:|']
    gates=['Lower > +2','Inside (−2, +2)','Lower > 0','Lower > −0.10']
    for (k,passed),gate in zip(r['decisions'].items(),gates,strict=True):
        x=e[k]
        n=4 if k=='volume' else 2
        lines.append(f"| {LABELS[k]} | {fmt(x['maps'][0],n)} | {fmt(x['maps'][1],n)} | {ci(x,n)} | {gate} | {'Yes' if passed else 'No'} |")
    lines+=['',f"Support checks passed = {r['support']}. Joint confirmation = {r['confirmed']}. "
            'The local test concerns changes in service when other robots change their first choices. '
            'P and M give every locally informed carrier the same initial destination.','',
            '## Other comparisons','',
            'The first five comparisons form a separate simultaneous 95% family. '
            'The clean control uses a pointwise 95% interval. Superiority requires a strictly positive lower bound.','',
            '| Contrast | East | West | Combined [interval] | Superiority |','|---|---:|---:|---:|:---:|']
    for k in (*r['superiority'],'clean_vs_masked'):
        x=e[k]
        passed='Yes' if r['superiority'].get(k) else 'No' if k in r['superiority'] else 'Descriptive'
        lines.append(f"| {LABELS[k]} | {fmt(x['maps'][0])} | {fmt(x['maps'][1])} | {ci(x)} | {passed} |")
    lines+=['','## Requests and paired changes','',
            'Counts pool orders, so subgroup count ratios can differ from the equally weighted estimates. '
            'A gain means only P met the deadline. A loss means only M did. The remaining group has no local read and no assigned peer opportunity.','',
            '| Layout | Group | Contributing starts | Requests | M | P | Gains | Losses | Gains / losses with unchanged first destination |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,x in [('East',r['layouts']['3']),('West',r['layouts']['4']),('Pooled',t)]:
        for g in ['peer','local','none','all']:
            a,b,c=x[g],x[g+'/masked'],x[g+'/priority']
            lines.append(f"| {name} | {g} | {a['starts']:,} | {a['n']:,} | {b['on_time']:,} | {c['on_time']:,} | "
                         f"{b['wins_P']:,} | {b['losses_P']:,} | {b['same_choice_wins_P']:,} / {b['same_choice_losses_P']:,} |")
    lines+=['','## All seven policies','',
      'Each policy faces the same 15,360 requests. First choice refers to the planned destination, including plans for orders never dispatched. '
      'Closure is the simulator’s administrative order event. Gains and losses compare P to the indicated row.','',
      '| Policy | Correct first choice | Picked by 270 s | Closed by 270 s | Picked by 300 s | P gains | P losses |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for k,name in NAMES.items():
        a=t['all/'+k]
        lines.append('| '+name+' | '+' | '.join(f'{a[z]:,}' for z in ['first_correct','on_time','closure','completed','wins_P','losses_P'])+' |')
    d=t['local/route']
    lines+=['','## Disagreements with the original receiver','',
            f"Among {t['local']['n']:,} orders with a successful local observation, {t['local']['local_errors']:,} local reads were stale. "
            f"P and D differed on {d['changes']:,} first choices. Keeping the read restored {d['corrected_P']:,} correct choices and displaced {d['spoiled_P']:,} correct choices. "
            f"Across all local orders P gained {d['wins_P']:,} deadlines and lost {d['losses_P']:,} versus D. "
            'These are fleet policy comparisons. Some outcomes change without any change in that order’s choice.','',
            f"Across {t['fleet']['starts']} common warm-ups the engine simulated {t['fleet']['distinct']:,} distinct closed-loop shifts. "
            'Identical decision vectors within a start shared one shift.','']
    return '\n'.join(lines)

def examples(path):
    # Define a deterministic illustration set, never used to estimate any effect.
    cases={}
    with gzip.open(path) as f:
        for line in f:
            r=json.loads(line)
            m,p=[r['arms'][k] for k in ('masked','priority')]
            for i,(a,b) in enumerate(zip(m['jobs'],p['jobs'])):
                group=r['meta'][i][6]
                if not group:continue
                hit1,hit2=[150<=j[10]<=270 for j in (a,b)]
                if hit1==hit2:continue
                if group==1 and (a[5]==b[5] or (b[5]==b[4])!=hit2):continue
                key=('local' if group==2 else 'peer')+('Gain' if hit2 else 'Loss')
                if key in cases:continue
                cases[key]=dict(seed=r['seed'],layout=r['map'],order=a[0],carrier=a[1],truth=a[4],
                    local=r['meta'][i][5],packet=r['radio']['route'][i][4],stations=r['stations'],
                    racks=r['coords'][2*i:2*i+2],otherChanges=sum(x[5]!=y[5] for x,y in zip(m['jobs'],p['jobs']))-int(a[5]!=b[5]),
                    arms=[dict(choice=j[5],picked=j[10],frames=arm['xy']) for arm,j in [(m,a),(p,b)]])
            if len(cases)==4:break
    assert len(cases)==4
    return cases

if __name__=='__main__':
    result=json.loads((HERE/'results.json').read_bytes())
    path=HERE/'paired.jsonl.gz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==result['archive']
    targets=[(HERE/'tables.md',tables(result).encode())]
    if '--site' in sys.argv:
        out=HERE.parents[2]/'docs'/'assets'/'e13.json'
        out.parent.mkdir(exist_ok=True,parents=True)
        data=dict(archive=result['archive'],cases=examples(path))
        targets.append((out,json.dumps(data,separators=(',',':')).encode()))
    for p,data in targets:
        if '--verify' in sys.argv:assert p.read_bytes()==data
        else:p.write_bytes(data)
        print(p.name,hashlib.sha256(data).hexdigest())
