"""Independent clock and accounting checks for the archived native traces."""
from pathlib import Path
import hashlib, gzip, json, math, statistics
from collections import Counter
D=Path(__file__).resolve().parent

def by_deadline(t,deadline):
    return int(t!=-1 and 0<=t<=deadline)

def main():
    assert __debug__
    assert [by_deadline(t,120) for t in (-1,0,119,120,121)]==[0,1,1,1,0]
    data=(D/'paired.jsonl.gz').read_bytes()
    ref=json.loads((D/'e10.json').read_bytes())
    assert ref['archive_sha256']==hashlib.sha256(data).hexdigest()
    lines=gzip.decompress(data).splitlines()
    checks=Counter()
    stats={}
    seeds=set()
    subjects=set()
    rr=Counter()
    correct=Counter()
    datasets=[]
    for line in lines:
        block=json.loads(line)
        n=block['n']; seed=block['seed']
        assert seed not in seeds
        seeds.add(seed)
        records=block['rows']
        assert len(records)==10
        canonical=records['l50_masked']['jobs']
        pairs={p[0]:(p[1],p[2]) for p in block['pos']}
        assert len(pairs)==len(block['pos'])
        identity=tuple((pairs[j[3]],pairs[j[4]],j[5]) for j in canonical)
        assert identity not in subjects
        subjects.add(identity)
        for key,row in records.items():
            assert row['n']==n and row['seed']==seed
            c=stats.setdefault((n,key),Counter())
            assert len(row['jobs'])==2*n
            checks['shifts']+=1
            checks['collisions']+=row['collisions']
            checks['motion_frames']+=len(row['frames'])+1
            controls=records[key.split('_')[0]+'_masked']['jobs']
            charges=Counter()
            for i,j in enumerate(row['jobs']):
                assert canonical[i][:6]==j[:6] and j[0]==i
                assert j[6]==controls[i][6] and j[9]==(j[6] if j[8]<0 else j[8])
                released=0 if i<n else 150
                due=released+120
                assert j[10:12]==[released,due]
                seen=[j[k] for k in (12,18,13,19,14,15)]
                # All events present through completion must occur in causal order.
                assert seen==sorted(seen,key=lambda v:301 if v<0 else v)
                assert all(v==-1 or released<=v<=300 for v in seen)
                if j[14]>=0:
                    assert j[16] in {s[0] for s in block['stations']}
                else:assert j[16]==-1
                c['on']+=by_deadline(j[14],due)
                c['volume']+=int(j[14]>=0)
                c['due']+=1
                c['station_on']+=by_deadline(j[19],due)
                c['closed_on']+=by_deadline(j[15],due)
                c['closed']+=int(j[15]>=0)
                c['verified_correct']+=int(j[18]>=0 and j[9]==j[5])
                checks['order_records']+=1
                checks['repeat_attempts']+=int(j[17]>1)
                if key=='l50_p25_private':
                    rr[j[7]]+=1
                    correct[j[7]]+=int(j[7]==j[8])
                charges[j[2]]+=2
            assert len(charges)==n and set(charges.values())=={4}
        for peer in (25,100):
            for mode in ('clean','private'):
                a,b=[records[f'l{l}_p{peer}_{mode}'] for l in (50,80)]
                assert all(x[7:9]==y[7:9] for x,y in zip(a['jobs'],b['jobs']))
        checks['starts']+=1
    assert checks['shifts']==640 and checks['order_records']==44800 and len(subjects)==64
    for (n,k),c in stats.items():
        assert all(ref['totals'][str(n)][k][field]==count for field,count in c.items())
    def diff(l,p,vol=False):
        rates=[]
        for n in (20,50):
            a=stats[n,f'l{l}_p{p}_private'];b=stats[n,f'l{l}_masked']
            rates.append((a['volume']-b['volume'])/(n*32) if vol else 100*(a['on']-b['on'])/(2*n*32))
        return statistics.mean(rates)
    high=diff(50,100)
    calc=[high,high-diff(80,100),high-diff(50,25),high-diff(80,100)-diff(50,25)+diff(80,25),diff(50,100,True)]
    assert all(abs(t['interval'][0]-x)<1e-9 for t,x in zip(ref['primary'],calc,strict=True))
    check={'verified':dict(checks),'primary_recalculation':calc,
        'ternary_expected_retention':math.exp(2)/(math.exp(2)+2),
        'l50_p25_by_true_symbol':{k:dict(records=rr[k],retained=correct[k]) for k in rr}}
    (D/'validation.json').write_bytes((json.dumps(check,indent=2,sort_keys=True)+'\n').encode())
    print(check)
if __name__=='__main__':
    main()
