"""Development only. Does a path put a robot near either candidate before dispatch?"""
from pathlib import Path
import sys, json
import numpy as np
import run as r

def matching(mask):
    # Maximum number of requests served by distinct senders. Exclude self.
    owner={}
    def augment(i,seen):
        for robot in np.flatnonzero(mask[i]):
            if robot in seen: continue
            seen.add(robot)
            if robot not in owner or augment(owner[robot],seen):
                owner[robot]=i
                return True
        return False
    for i in range(len(mask)):
        augment(i,set())
    assert len(set(owner.values()))==len(owner) and all(mask[i,j] and i!=j for j,i in owner.items())
    return len(owner)

def proximity(frames, carriers, points, age):
    # Coordinates in cm. Only unladen robots can read in this proximity model.
    # All frames are strictly before 150 s. No tag, report or service labels.
    assert frames.shape == (150,len(carriers),4)
    assert (frames[:,:,0]==carriers[None,:]).all()
    sample=frames[-age:]
    delta=sample[:,None,:,None,1:3]-points[None,:,None,:,:]
    d2=(delta*delta).sum(axis=-1).min(axis=-1)
    valid=(sample[:,None,:,3]==-1)
    rows={}
    for cm in (40,120):
        # axes: planned order, potential reader
        contacts=((d2<=cm*cm)&valid).any(axis=0)
        idx=np.arange(len(carriers))
        own=contacts[idx,idx].copy()
        assigned=contacts[idx,(idx+1)%len(carriers)]
        contacts[idx,idx]=False
        any_peer=contacts.any(axis=1)
        assert np.all(~assigned|any_peer)
        rows[f'{age}s_{cm}cm']=[int(a.sum()) for a in (own,assigned,any_peer,any_peer&~own)]
        count=matching(contacts&~own[:,None])
        assert int((assigned&~own).sum())<=count<=int((any_peer&~own).sum())
        rows[f'{age}s_{cm}cm'].append(count)
    return rows

def main(build):
    digest=r.frozen(build)
    output={'study':'development proximity check only','lock':digest,
            'counts':['own','assigned_peer','any_peer','any_peer_without_own','matched_without_own'],'starts':[]}
    for n in (20,50):
        for i in range(8):
            seed=6200000+1000*n+i
            assert (n,seed) not in set(r.seeds())
            trial=r.simulate(build,seed,n,[('dev',('masked',50,100))],full=True)['dev']
            # Wave two pods are disjoint and immobile throughout wave one.
            jobs=trial['jobs']
            assert len({j[c] for j in jobs for c in (3,4)})==4*n
            assert all(j[10]==150 for j in jobs[n:])
            loc={i:[x,y] for i,x,y in trial['pos']}
            pairs=[[j[3],j[4]] for j in jobs[n:]]
            points=np.asarray([[loc[a],loc[b]] for a,b in pairs],dtype=np.int64)
            bots=np.array([j[1] for j in jobs[n:]])
            assert [j[2] for j in jobs[n:]]==np.roll(bots,-1).tolist()
            frames=np.asarray(trial['frames'][:150],dtype=np.int64)
            assert not np.isin(frames[:,:,3],pairs).any()
            out={}
            for age in (30,150):
                out.update(proximity(frames,bots,points,age))
            for a,b in [('30s_40cm','30s_120cm'),('30s_120cm','150s_120cm'),('30s_40cm','150s_40cm')]:
                assert np.all(np.array(out[a][:3])<=out[b][:3])
            output['starts'].append(dict(seed=seed,robots=n,counts=out))
        print('Done',n,flush=True)
    for n in (20,50,None):
        starts=[x for x in output['starts'] if not n or x['robots']==n]
        print(n,sum(x['robots'] for x in starts),{k:np.sum([x['counts'][k] for x in starts],axis=0).tolist() for k in out})
    target=Path(__file__).with_suffix('.json')
    if target.exists():
        old=json.loads(target.read_bytes())
        assert len(old['starts'])==len(output['starts'])
        for x,y in zip(old['starts'],output['starts']):
            assert x['seed']==y['seed']
            assert all(y['counts'][k][:len(v)]==v for k,v in x['counts'].items())
    r.save(target,(json.dumps(output,indent=2)+'\n').encode())
if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
