"""Run after run.py. Reconstruct the original order ledger before scoring."""
from run import HERE,N,FIRST,MODES,ACTIVE,FIXED,CAPS,s,a,conditions,simulate,freeze
import numpy as np
import json, gzip

def interval(v,f):
    lo,hi=np.quantile(v[1:],[.025/f,1-.025/f])
    return [float(x) for x in (v[0],lo,hi)]

def calculate():
    key=freeze()
    blob=(HERE/"paired.jsonl.gz").read_bytes()
    data=[json.loads(l) for l in gzip.decompress(blob).splitlines()]
    assert len(data)==N
    # Reuse original, independent native-event and offered-order checks.
    a.conditions=conditions
    a.audit(data)
    for i,r in enumerate(data):
        assert r["study"]==91 and r["period"]==(22,13)[i%2] and r["seed"]==FIRST+i and r["lock"]==key
        for name,period,arm,opts in conditions(None,r["period"]):
            x=r["arms"][name]
            assert 0<=x.get('positive_matches',0)<=x.get('positive_truth',0)<=x['packets']
            assert x.get('positive_matches',0)<=x.get('truth_matches',0)<=x['packets']
            schedules={'silent':(), 'fixed':(0,200), 'late':(100,300), 'early':(0,100), 'every':s.SLOTS}
            senders=[0]*4
            queries=0
            for t,(t2,ids,nq) in zip(s.SLOTS,x["events"],strict=True):
                assert t==t2 and sorted(set(ids))==ids and 0<=nq<=4
                assert all(0<=j<4 for j in ids)
                if opts["schedule"] in schedules:
                    assert ids==([0,1,2,3] if t in schedules[opts["schedule"]] else [])
                if opts["schedule"]=="pull": assert len(ids)<=nq and bool(ids)==bool(nq)
                assert opts['schedule']=="pull" or nq==0
                for j in ids: senders[j]+=1
                queries+=nq
                if not ids:
                    assert not any(v[5] for v in x["slots"] if v[0]==t)
            assert x["sent"]==senders and x["queries"]==queries
            if name=="silent": assert not any(senders) and x['max_charge']==0
            if opts['schedule'] in FIXED: assert senders==[2]*4
            if opts['schedule']=='early': assert [t for t,ids,_ in x["events"] if ids]==[0,100]
            if (i==0 and opts['budget']==.5) or (i==1 and opts['budget']==4):
                assert simulate(r['seed'],period,arm,opts)==x
    rng=np.random.default_rng(5756011)
    w=np.ones((20001,N),float)
    for parity in (0,1):
        w[1:,parity::2]=rng.multinomial(N//2,np.full(N//2,2/N),20000)
    rates,totals={},{}
    for key in ['silent']+sorted(set(data[0]["arms"])-{'silent'}):
        rows=[r["arms"][key] for r in data]
        m=w @ np.array([[x['on'],x['due']] for x in rows],float)
        rates[key]=100*m[:,0]/m[:,1]
        t=a.summarize(rows)
        t["potential_admissions"]=t.pop('opened')
        t["logical_messages_per_shift"]=(t["packets"]+t["queries"])/N
        t["mean_peak_charge"]=t["sum_max_charge"]/N
        b=float(key.split('_')[-1]) if key!='silent' else 0
        cap=5 if key.startswith('every_') else 2
        t["mean_sender_charge"]=b*t["packets"]/(cap*4*N)
        t["exhausted_sender_shifts"]=sum(n==cap for x in rows for n in x['sent'])
        t["truthful_nonblank_share"]=t.get("positive_matches",0)/t['positive_truth'] if t['positive_truth'] else None
        t["vs_silent_pp_pointwise"]=interval(rates[key]-rates['silent'],1)
        totals[key]=t
    primary,secondary={},{}
    for mode in ACTIVE:
        for ctrl in FIXED:
            label=f"{mode} - {ctrl}"
            ds=[]
            for b in CAPS:
                d=rates[f'{mode}_{b}']-rates[f'{ctrl}_{b}']
                ds.append(d)
                secondary[f"{label} at {b}"]=interval(d,24)
            primary[label]=interval(np.mean(ds,axis=0),6)
    out=dict(shifts=N*len(totals), starts=N, archive_sha256=s.digest(blob),primary=primary,
             by_cap=secondary,totals=totals)
    p=HERE/"estimates.json"
    p.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n',encoding="utf-8")
    lines=['# E9R · Public scheduling under tight sender budgets','',
       f'{N} fresh paired starts, {out["shifts"]:,} simulated shifts. All conditions faced {totals["silent"]["due"]:,} due orders. See the [design](plan.md) and [estimates](estimates.json).',
       '', 'Differences are percentage points of on-time service. The pooled column averages four budget-specific effects. Each pooled interval belongs to the same six-test 95% simultaneous family. The 24 budget intervals form a separate family.','',
       '| Schedule difference | Equal-weight mean | ε 0.5 | ε 1 | ε 2 | ε 4 |','|---|---|---|---|---|---|']
    def fmt(v):
        return f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
    for label,values in primary.items():
        lines.append('| '+' | '.join([label,fmt(values)]+[fmt(secondary[f"{label} at {b}"]) for b in CAPS])+' |')
    lines+=['','The sender cap applies to broadcasts. Queries are counted separately as logical messages. Mean peak is the average across shifts of the most heavily charged sender. Reads count receiver opportunities with at least one addressed, nonblank payload actually admitted. The positive-symbol accuracy denominator excludes truthful blanks.','',
      '| Schedule | On time | Rate (%) | vs silent (pointwise 95%) | Volume/shift | Broadcasts | Queries | Total messages | Mean ε/sender | Mean peak ε | Exhausted / 256 | Reads | Positive matches / opportunities |',
      '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in ['silent']+[f'{m}_{b}' for b in CAPS for m in MODES]:
        t=totals[k]
        lines.append(f'| {k} | {t["on"]} | {t["on_time_pct"]:.2f} | {fmt(t["vs_silent_pp_pointwise"])} | {t["per_shift"]:.2f} | {t["packets_per_shift"]:.2f} | {t["requests_per_shift"]:.2f} | {t["logical_messages_per_shift"]:.2f} | {t["mean_sender_charge"]:.3f} | {t["mean_peak_charge"]:.2f} | {t["exhausted_sender_shifts"]} | {t["addressed_reads"]} | {t["positive_matches"]} / {t["positive_truth"]} |')
    (HERE/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(primary,indent=2))

if __name__=="__main__":
    calculate()
