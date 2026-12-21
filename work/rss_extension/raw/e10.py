"""Summarize E10 from native events, without simulator, fitting or exclusions."""
import numpy as np
import run as r
from audit import load,weights,ci,fmt,test,header,publish

def timely(arr,col):
    return (arr[...,col]>=0)&(arr[...,col]<=arr[...,11])

def indicators(x):
    a=np.array(x["jobs"])
    on=timely(a,14)
    good=a[:,5]==a[:,9]
    assert int(on.sum())==r.counts(x)['on']
    return dict(due=len(a),on=int(on.sum()),volume=int(sum(a[:,14]>=0)),
        station_on=int(sum(timely(a,19))),closed_on=int(sum(timely(a,15))),
        closed=int(sum(a[:,15]>=0)),correct_plan=int(sum(good)),
        dispatched=int(sum(a[:,12]>=0)),visits=int(sum(a[:,18]>=0)),
        verified_correct=int(sum((a[:,18]>=0)&good)),
        retries=int(sum(a[:,17]>1)),collisions=int(x['collisions']),
        distance_cm=int(x['distance']))

def transitions(blocks):
    p='l50_p100_private'
    m='l50_masked'
    transitions={}
    for fleet in r.SIZES:
        A,B=[np.array([b['rows'][k]['jobs'] for b in blocks if b['n']==fleet]) for k in (p,m)]
        x,y=timely(A,14),timely(B,14)
        c,d=[j[...,5]==j[...,9] for j in (A,B)]
        table={}
        for name,subset in [('corrected',c&~d),('reversed',~c&d),('unchanged',c==d)]:
            table[name]=dict(orders=int(subset.sum()),gains=int((subset&x&~y).sum()),
                             losses=int((subset&~x&y).sum()),ties=int((subset&(x==y)).sum()))
        assert sum(v["orders"] for v in table.values())==x.size
        assert sum(v["gains"]-v["losses"] for v in table.values())==int(x.sum()-y.sum())
        transitions[fleet]=table
    return transitions

def main():
    blocks,sha=load()
    w=weights(blocks)
    summary={}; rate={}; volume={}; diag={}
    for k,_ in r.arms():
        stat=[indicators(b['rows'][k]) for b in blocks]
        values=np.array([[100*s['on']/s['due'],s['volume']/b['n'],100*s['station_on']/s['due'],
                          100*s['closed_on']/s['due']] for s,b in zip(stat,blocks)])
        m=w@values
        rate[k]=m[:,0]; volume[k]=m[:,1]; diag[k]=m[:,2:]
        for n in r.SIZES:
            t=[s for s,b in zip(stat,blocks) if b['n']==n]
            sums={field:sum(s[field] for s in t) for field in t[0]}
            sums['service_pct']=100*sums['on']/sums['due']
            sums['volume_per_shift']=sums['volume']/len(t)
            summary.setdefault(n,{})[k]=sums
    def diff(l,p):
        return rate[f'l{l}_p{p}_private']-rate[f'l{l}_masked']
    ref=diff(50,100)
    vol=volume['l50_p100_private']-volume['l50_masked']
    primary=[
        test('Private vs masked, weak cue and full coverage (pp)',ref,5,2),
        test('Extra benefit with a weak vs reliable cue at full coverage (pp)',ref-diff(80,100),5),
        test('Extra benefit with full vs limited coverage at weak cue (pp)',ref-diff(50,25),5),
        test('Cue by coverage interaction in the benefit (pp)',ref-diff(80,100)-diff(50,25)+diff(80,25),5),
        test('Service volume difference per robot, reference',vol,5,-.1)]
    paired=transitions(blocks)
    milestones=diag['l50_p100_private']-diag['l50_masked']
    extra={'arrival':ci(milestones[:,0]),'closed':ci(milestones[:,1])}
    lines=['# E10 · When a better first visit changes timely service','',
        f'{len(blocks)} paired starts and {len(rate)*len(blocks)} shifts in adapted RAWSim-O v1.0.14. Each policy faced {sum(n*2*r.PAIRS for n in r.SIZES):,} due requests. Results give equal weight to the two fleet settings. The reference is a 50% accurate local cue and complete peer scan coverage.','',
        'Effects use 20,000 paired resamples within fleet size. Each test uses a two-sided Bonferroni interval. Volume counts all native station item-service events through 300 seconds. The reference service-rate target was two percentage points.','']+header(primary)
    lines+=['','## Timing sensitivity','',
      'Reference effect on correct-pod arrival by the due time, '+fmt(extra['arrival'])+' percentage points. Reference effect on order closing by the due time, '+fmt(extra['closed'])+' points. These are pointwise 95% intervals. The primary endpoint is item service at the station, between those events.',
      '', '## Fleet results','',
      'The prefix l gives cue accuracy. The prefix p gives scan coverage. All columns with counts sum across the full fleet stratum. “Right visits” counts planned first stops at the correct address that the robot actually reached. Each service gain uses the masked arm at the matching cue level. These fleet intervals are pointwise.','']
    for n,data in summary.items():
        idx=[i for i,b in enumerate(blocks) if b['n']==n]
        lines += [f'### {n} robots · {len(idx)} starts','',
            '| Condition | Timely / due | Rate (%) | Gain vs mask (pp) | Reached first stop | Right visits | Arrived on time | Closed on time | Volume / shift |',
            '|---|---:|---:|---|---:|---:|---:|---:|---:|']
        for k,t in data.items():
            g=k.split('_')[0]+'_masked'
            ds=np.array([(indicators(blocks[i]['rows'][k])['on']-indicators(blocks[i]['rows'][g])['on'])*100/(2*n) for i in idx])
            t['gain_pointwise_pp']=ci(2*w[:,idx]@ds)
            assert abs(t['gain_pointwise_pp'][0]-t['service_pct']+data[g]['service_pct'])<1e-8
            label='Reference' if k==g else fmt(t['gain_pointwise_pp'])
            lines.append(f'| {k} | {t["on"]} / {t["due"]} | {t["service_pct"]:.2f} | {label} | {t["visits"]} | {t["verified_correct"]} | {t["station_on"]} | {t["closed_on"]} | {t["volume_per_shift"]:.2f} |')
        lines.append('')
    lines+=['## How often did an order change status?','',
        'Every due order in the reference comparison appears once. Rows classify the initial address the policy selected at release, even if the robot never reached it. A gain means timely only with private reports. A loss means timely only with masking. Congestion and station queues couple different robots, so this breakdown describes mechanisms without attributing a causal effect to one changed visit.','',
        '| Robots | First choice relative to masking | Orders | Gains | Losses | Unchanged status |','|---|---|---:|---:|---:|---:|']
    for n,subsets in paired.items():
        for k,t in subsets.items():
            lines.append(f'| {n} | {k} | {t["orders"]} | {t["gains"]} | {t["losses"]} | {t["ties"]} |')
    lines+=['','The warehouse software reserves the true pod. A peer symbol affects which location the robot verifies first. A wrong check adds a real unladen path in the simulator. The peer data are synthetic. Differences between fleets also reflect load because both settings retain four stations.']
    publish('e10',dict(archive_sha256=sha,primary=primary,totals=summary,transitions=paired,timing=extra),lines)
if __name__=='__main__':main()
