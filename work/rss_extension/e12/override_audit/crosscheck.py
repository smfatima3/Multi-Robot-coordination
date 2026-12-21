"""Standalone checks of the intervention archive, reusing no receiver or scoring code."""
import gzip,json,math,hashlib
from pathlib import Path
from collections import Counter
BASE=Path(__file__).resolve().parent

def verify(graph):
    study='graph' if graph else 'native'
    ref=json.loads((BASE/'results.json').read_bytes())[study]
    path=BASE.parent/('graph' if graph else '')/'paired.jsonl.gz'
    src=path.read_bytes()
    assert hashlib.sha256(src).hexdigest()==ref['original']
    b=(BASE/(study+'.json.gz')).read_bytes()
    assert hashlib.sha256(b).hexdigest()==ref['replay_sha256']
    alt=json.loads(gzip.decompress(b))['records']
    counts=Counter()
    by_age=Counter()
    endpoints=Counter()
    transitions=Counter()
    for line,record in zip(gzip.decompress(src).splitlines(),alt,strict=True):
        row=json.loads(line)
        assert row['seed']==record['seed']
        arm=row['arms']
        if graph:
            old=arm['masked'];prior=arm['private']
            m=[j[5] for j in old]; d=[j[5] for j in prior]
            truth=row['truth']; obs=row['own']
        else:
            old=arm['masked']['jobs'];prior=arm['route']['jobs']
            m=[j[5] for j in old]; d=[j[5] for j in prior]
            truth=[j[4] for j in old]; obs=[(r[5],150-r[4]/2 if r[4]>=0 else -1) for r in row['meta']]
        p=[value if value>=0 else d[i] for i,(value,age) in enumerate(obs)]
        l=[d[i] if value>=0 else m[i] for i,(value,age) in enumerate(obs)]
        choices={'M':m,'D':d,'P':p,'L':l}
        conflicts=[i for i in range(20) if p[i]!=d[i]]
        assert conflicts==record['changed']
        for i in conflicts:
            choices['drop'+str(i)]=d[:i]+[p[i]]+d[i+1:]
        assert set(record['refs'])==set(choices)
        counts['affected_starts']+=bool(conflicts)
        counts['paired_starts']+=1
        times={}
        for k,v in choices.items():
            label=record['refs'][k]
            assert v==choices[label]
            if label in ('M','D'):
                jobs=old if label=='M' else prior
                jobs=[j[6:12] for j in jobs] if graph else jobs
            else:
                new=record['new'][label]
                assert v==new['choice']
                jobs=new['events']
            times[k]=[j[2 if graph else 10] for j in jobs]
            if not graph:
                assert [j[5] for j in jobs]==v
                for i,j in enumerate(jobs):
                    assert j[1:5]==old[i][1:5]
                    if j[9]>=0:assert (j[16]>0)==(j[4]!=j[5])
                    if obs[i][0]>=0 and k in ('D','M','P','L'):
                        for col,event in [(15,'arrived'),(10,'item_service'),(11,'closed')]:
                            endpoints[k+'_'+event]+=int(0<=j[col]<=270)
        for i,(value,age) in enumerate(obs):
            if value<0:continue
            assert value==m[i]==p[i]
            counts['local']+=1
            if graph:
                _,geo,read,_,pkt=prior[i][:5]
            else:
                _,geo,_,read,pkt,_=row['radio']['route'][i]
            allowed=geo>=0 and pkt>=0
            assert d[i]==(pkt if allowed else value)
            good=int(value==truth[i])
            if allowed:
                band='at_most_30s' if age<=30 else 'over_30s'
                by_age[band+'_admitted']+=1
                by_age[band+'_own_right']+=good
                by_age[band+'_packet_right']+=int(pkt==truth[i])
            if value!=d[i]:
                counts['reversed' if good else 'corrected']+=1
            if geo>=0:
                counts[('right_' if good else 'wrong_')+('opposite_scan' if read==1-value else 'other_scan')]+=1
            def ok(k):return int(0<=times[k][i]<=(55 if graph else 270))
            transitions[('disputed' if i in conflicts else 'same')+'_'+str(ok('D')-ok('M'))]+=1
            for k in ('M','D','P','L'):
                counts[k]+=ok(k)
    for k in ('M','D','P','L'):
        assert counts[k]==ref['counts']['local'][k]['timely']
    for flag,label in [('right','harm'),('wrong','fix')]:
        q=math.exp(2)
        expected=(counts[flag+'_opposite_scan']*q+counts[flag+'_other_scan'])/(q+2)
        assert abs(expected-ref['expected'][label]['mean'])<1e-9
    for group,key in [('same','unaffected_choice'),('disputed','disputed')]:
        assert transitions[group+'_1']==ref['effects']['D-M'][key]['gain']
        assert transitions[group+'_-1']==ref['effects']['D-M'][key]['loss']
    return dict(checks=dict(counts),age=dict(by_age),original_transitions=dict(transitions),local_endpoint_totals=dict(endpoints))
if __name__=='__main__':
    out={k:verify(k=='graph') for k in ('native','graph')}
    (BASE/'verification.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
    print(out)
