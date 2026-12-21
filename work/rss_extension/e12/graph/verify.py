"""Verify all recorded graph outcomes and replay four starts with independent transition checks."""
import json,gzip,hashlib,math
from pathlib import Path
from collections import Counter
from network import Map,original
from trial import run,stream,history,END,DUE,ARMS
HOME=Path(__file__).resolve().parent
def H(b):return hashlib.sha256(b).hexdigest()
def main():
    lock=json.loads((HOME/'protocol.json').read_bytes())
    for name,h in lock['code'].items():assert H((HOME/name).read_bytes().replace(b'\r\n',b'\n'))==h
    report=json.loads((HOME/'results.json').read_bytes())
    raw=(HOME/'paired.jsonl.gz').read_bytes()
    assert H(raw)==report['archive_sha256']
    rows=[json.loads(x) for x in gzip.decompress(raw).splitlines()]
    controls=json.loads((HOME/'original.json').read_bytes())
    counts=Counter()
    for area in range(2):
        g=Map(area,False)
        assert all(lock['inputs'][f]==v for f,v in g.files.items())
        assert original(g)==controls[area+2]
        native=g.reserve
        def checked(at,goal,t):
            nxt=native(at,goal,t)
            assert len(set(nxt))==len(at)
            for i,(u,v) in enumerate(zip(at,nxt)):
                assert v==u or v in g.nbr[u]
                assert all(i==k or u!=q or v!=at[k] for k,q in enumerate(nxt))
            counts['verified_collision_free_steps']+=1
            return nxt
        g.reserve=checked
        subset=[s for s in rows if s['area']==area]
        aggregate=Counter()
        for number,s in enumerate(subset):
            seed=s['seed']
            if number<2:
                replay=run(g,seed)
                assert json.loads(json.dumps(replay))=={k:v for k,v in s.items() if k!='lock'}
                counts['exact_replays']+=1
            states=history(seed)
            assert [r[-1] for r in states]==s['truth']
            assert [r[0] for r in states]==s['record']
            flip=stream(seed,'radio')
            coins=[(flip.random(),flip.random()) for _ in s['truth']]
            for arm,records in s['arms'].items():
                assert sorted(r[0] for r in records)==list(range(20))
                for i,r in enumerate(records):
                    sender,exposure,cache,age,packet,choice,visit,pick,done,move,recover,wait=r[:12]
                    personal,own_age=s['own'][i]
                    assert i!=sender
                    if arm=='fixed':assert sender==(i+1)%20
                    if personal>=0:assert 2<=own_age<=30 and states[i][60-own_age]==personal
                    if cache>=0:assert 2<=exposure<=age<=30 and cache==states[i][60-age]
                    else:assert age<0
                    if arm in ('private','accept','fixed','recency'):
                        prob,other=coins[sender]
                        value=cache if prob<math.exp(2)/(math.exp(2)+2) else sorted({-1,0,1}-{cache})[int(other>=.5)]
                        assert packet==value
                    elif arm=='clean':assert packet==cache
                    else:assert packet==-1
                    expected=personal if personal>=0 else s['record'][i]
                    if arm=='record':expected=s['record'][i]
                    if arm=='oracle':expected=s['truth'][i]
                    if packet>=0 and (exposure>=0 or arm=='accept'):expected=packet
                    assert expected==choice and choice in (0,1)
                    assert move+wait==(END if done<0 else done)
                    assert done<0 or 0<=visit<=pick<=done
                    if 0<=done<=DUE:aggregate[arm]+=1
                    if 0<=pick and choice!=s['truth'][i]:
                        assert recover>=g.l1(*s['pairs'][i])
                    counts['order_policy_records']+=1
            for i,label in enumerate(s['group']):
                expected='local' if s['own'][i][0]>=0 else 'peer' if s['arms']['private'][i][1]>=0 else 'none'
                assert label==expected
        assert all(aggregate[k]==report['layouts'][str(area)]['arms'][k]['timely'] for k in ARMS)
    print(counts)
    (HOME/'checks.json').write_bytes((json.dumps(dict(counts),indent=2)+'\n').encode())
if __name__=='__main__':main()
