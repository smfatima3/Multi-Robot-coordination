"""Recreate the radio, inventory and outcome calculations without the policy module."""
from pathlib import Path
import json,gzip,hashlib,sys
import numpy as np
from collections import defaultdict
from math import exp
HERE=Path(__file__).resolve().parent
def digest(b):return hashlib.sha256(b).hexdigest()

def check_cache(s):
    n=s['n']
    assert n==20 and len(s['meta'])==n
    masks=s['arms']['masked']['jobs']
    c=s['counts']
    assert c==sorted(c,reverse=True) and c[-1]==len(s['visible'])
    truth=[j[4] for j in masks]
    ver=np.random.default_rng([s['seed'],2])
    changes=ver.random(n)<.4
    when=ver.integers(-899,301,n)
    lookup={}
    old=np.bitwise_xor(truth,changes)
    chance=np.random.default_rng([s['seed'],3])
    log=defaultdict(list)
    hits=0
    for t,b,j,face in s['visible']:
        assert 1<=t<=296 and b in range(n) and j in range(n) and face in (0,1)
        key=(b,j,face)
        if key not in lookup or t-lookup[key][0]>1:valid=chance.random()>=.10
        else:valid=lookup[key][1]
        lookup[key]=(t,valid)
        version=int(old[j]) if t<when[j] else truth[j]
        log[j,b].append((t,valid,version,int(face==version)))
        hits+=valid
    assert hits==s['reads']
    def observation(i,b):
        records=log[i,b]
        seen=[r for r in records if r[1]]
        # Two simultaneously readable panels refer to one version. Both imply
        # the same address, but the first panel supplies the logged presence bit.
        if not seen:return [records[-1][0] if records else -1,-1,-1,-1]
        latest=max(r[0] for r in seen)
        at_time=[r for r in seen if r[0]==latest]
        assert len({r[2] for r in at_time})==1
        return [records[-1][0],latest,at_time[0][2],at_time[0][3]]
    assert sorted(x[0] for x in s['meta'])==list(range(n))
    a,b=np.random.default_rng([s['seed'],4]).random((2,n))
    for name in ('route','fixed','recent'):
        assert sorted(x[0] for x in s['radio'][name])==list(range(n))
        for i,m in enumerate(s['meta']):
            bot,record,flip,op,age,local,group,present=m
            assert record==old[i] and flip==(int(when[i]) if changes[i] else -1000)
            assert [op,age,local,present]==observation(i,bot)
            sender,contact,scan_t,val,packet,lab=s['radio'][name][i]
            assert bot!=sender
            if name=='fixed':assert sender==(bot+1)%n
            assert [contact,scan_t,val,lab]==observation(i,sender)
            assert group==(2 if local>=0 else int(s['radio']['route'][i][1]>=0))
            noise=[x for x in (-1,0,1) if x!=val]
            assert packet==(val if a[i]<1/(1+2*exp(-2)) else noise[int(b[i]>=.5)])
            fallback=local if local>=0 else record
            choices={name:packet if contact>=0 and packet>=0 else fallback}
            if name=='route':
                choices.update(masked=fallback,stale=record,perfect=truth[i],
                    clean=val if val>=0 else fallback,accept=packet if packet>=0 else fallback)
            for arm,choice in choices.items():
                j=s['arms'][arm]['jobs'][i]
                assert j[1]==bot and j[4]==truth[i] and j[5]==choice
                assert j[2:4]==[s['coords'][2*i][0],s['coords'][2*i+1][0]]
                stamps=[j[x] for x in (8,14,9,15,10,11)]
                assert stamps==sorted(stamps,key=lambda x: x if x>=0 else 301)
                assert j[6:8]==[150,270] and all(t==-1 or 150<=t<=300 for t in stamps)
                if j[10]>=0:assert j[12] in {q[0] for q in s['stations']}
                if j[9]>=0:assert j[16]>=0
    assert len({tuple(j[5] for j in arm['jobs']) for arm in s['arms'].values()})==s['simulations']
    assert all(arm['collisions']==0 for arm in s['arms'].values())
    assert all(len(arm['jobs'])==n and np.array(arm['xy']).shape==(21,n,2) for arm in s['arms'].values())

def motion(s,arm,period):
    # No inventory labels, scan events, or pod IDs in transit.
    loc=np.array(s['coords'],np.int64)[:,1:].reshape(20,2,2)
    carrier=[x[0] for x in s['meta']]
    xy=np.array(s['arms'][arm]['xy'],np.int64)[:period//5+1,carrier,:]
    best=np.square(xy[:,:,None,:]-loc[None,:,:,:]).sum(-1).min(0)
    return (np.sign(best[:,0]-best[:,1])+1)*.5

def evaluate(records):
    arm_names=sorted(records[0]['arms'])
    g=np.array([x['meta'] for x in records],np.int64)
    r=np.array([x['radio']['route'] for x in records],np.int64)
    mask=np.array([x['arms']['masked']['jobs'] for x in records],np.int64)
    truth=mask[:,:,4]
    present=r[:,:,1]>=0
    valid=r[:,:,2]>=0
    local=g[:,:,5]>=0
    out=dict(starts=len(records),groups={},arms={},counts=np.sum([x['counts'] for x in records],0).tolist())
    for label,idx in [('all',g[:,:,6]>=0),('peer',g[:,:,6]==1),('local',local),('both',local&present),('none',g[:,:,6]==0)]:
        use=idx&valid
        personal=idx&local
        out['groups'][label]=dict(count=int(idx.sum()),own_reads=int(personal.sum()),
            own_stale=int((truth[personal]!=g[:,:,5][personal]).sum()),
            opportunity=int((idx&present).sum()),read=int(use.sum()),
            peer_wrong_at_release=int((truth[use]!=r[:,:,3][use]).sum()),
            nonblank_admitted=int((idx&present&(r[:,:,4]>=0)).sum()),
            average_scan_age_s=float((150-r[:,:,2][use]/2).mean()) if use.any() else None,
            changed=int(((mask[:,:,5]!=np.array([x['arms']['route']['jobs'] for x in records])[:,:,5])&idx).sum()))
    def service(x):return (x[:,:,10]>=0)&(x[:,:,10]<=270)
    for arm in arm_names:
        jobs=np.array([x['arms'][arm]['jobs'] for x in records],np.int64)
        ok=service(jobs);served=jobs[:,:,10]>=0
        targets=jobs[:,:,5]==truth
        observer={}
        for sec in (25,50,100):
            guess=np.array([motion(s,arm,sec) for s in records])
            observer[str(sec)]=100*float(np.where(guess==.5,.5,guess==truth).mean())
        wait=jobs[:,:,10]-jobs[:,:,15]
        recovery=(jobs[:,:,16]>=0)&~targets
        out['arms'][arm]=dict(motion_pct=observer,timely=int(ok.sum()),service=int(served.sum()),
            correct=int(targets.sum()),gains=int((ok&~service(mask)).sum()),
            losses=int((~ok&service(mask)).sum()),arrival_by_due=int(((jobs[:,:,15]>=0)&(jobs[:,:,15]<=270)).sum()),
            closed_by_due=int(((jobs[:,:,11]>=0)&(jobs[:,:,11]<=270)).sum()),
            wrong_recovered=int(recovery.sum()),mean_recovery_m=float(jobs[:,:,16][recovery].mean()/100) if recovery.any() else None,
            waiting_after_arrival_s=float(wait[served].mean()),dispatch_lag_s=float((jobs[:,:,8][jobs[:,:,8]>=0]-150).mean()),
            retries=int((jobs[:,:,13]>1).sum()))
    out['packet_pct']=float(100*np.where(r[:,:,4]<0,.5,r[:,:,4]==truth).mean())
    out['symbol_retention_pct']=100*float((r[:,:,4]==r[:,:,3]).mean())
    return out

def main(dev=False):
    name='development' if dev else 'paired'
    blob=(HERE/(name+'.jsonl.gz')).read_bytes()
    rows=[json.loads(raw) for raw in gzip.decompress(blob).splitlines()]
    for row in rows:check_cache(row)
    result=dict(archive_sha256=digest(blob),all=evaluate(rows))
    if not dev:
        report=json.loads((HERE/'results.json').read_bytes())
        assert report['archive_sha256']==result['archive_sha256']
        for m in (1,2):
            mm=str(m)
            result[mm]=evaluate([x for x in rows if x['map']==m])
            ref=report['layouts'][mm]['cells']
            for group,cell in ref.items():assert result[mm]['groups'][group]['count']==cell['orders']
            for arm,values in result[mm]['arms'].items():
                assert values['timely']==ref['all']['on_time'][arm] and values['service']==ref['all']['served'][arm]
        (HERE/'audit.json').write_bytes((json.dumps(result,indent=2,allow_nan=False)+'\n').encode())
    print('Verified',len(rows),'starts',result['all']['groups']['all'], result['all']['arms']['route'])
if __name__=='__main__':main(sys.argv[1:]==['dev'])
