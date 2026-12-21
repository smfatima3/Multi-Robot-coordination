"""E12 graph endpoint, start-level uncertainty and motion audit."""
from network import Map,N
from trial import ARMS,DUE,END
from run import HERE,sha
import json,gzip
import numpy as np
def ci(x,f=1):
    if not np.isfinite(x).all():return None
    return [x[0],*np.quantile(x[1:],[.025/f,1-.025/f])]
def score(subset,g,rng):
    group=np.array([x['group'] for x in subset])
    truth=np.array([x['truth'] for x in subset])
    pairs=np.array([x['pairs'] for x in subset])
    loc=np.array(g.xy)[pairs]
    n=len(subset)
    assert n==256 and group.shape==(n,N)
    a={k:np.array([x['arms'][k] for x in subset]) for k in ARMS}
    assert all(z.shape==(n,N,25) for z in a.values())
    result={};y={};v={}
    for k,z in a.items():
        assert (np.sort(z[:,:,0],axis=1)==np.arange(N)).all() and (z[:,:,0]!=np.arange(N)).all()
        assert np.all((z[:,:,2]<0)==(z[:,:,3]<0))
        assert np.all((z[:,:,3]<0)|((z[:,:,3]>=2)&(z[:,:,3]<=30)))
        assert (z[:,:,5]>=0).all()
        xy=np.array(g.xy)[z[:,:,12:].astype(int)]
        ds=((xy[:,:,:,None,:]-loc[:,:,None,:,:])**2).sum(-1).min(axis=2)
        guess=(np.sign(ds[:,:,0]-ds[:,:,1])+1)/2
        motion=np.where(guess==.5,.5,guess==truth)
        packet=np.where(z[:,:,4]<0,.5,z[:,:,4]==truth)
        done=z[:,:,8]
        y[k]=((done>=0)&(done<=DUE)).astype(int)
        v[k]=(done>=0).astype(int)
        result[k]=dict(timely=int(y[k].sum()),served=int(v[k].sum()),
            first_correct=int((z[:,:,5]==truth).sum()), motion60=float(motion.mean()*100),
            packet=float(packet.mean()*100) if k in ('private','clean','fixed','recency','accept') else None,
            mean_wait_to_service_or_horizon=float(z[:,:,11].mean()),
            mean_recovery_m=float(z[:,:,10].mean()))
    diff=y['private']-y['masked']
    assert (a['oracle'][:,:,5]==truth).all()
    stats=[];groups={}
    for label in ('peer','local','none'):
        mask=group==label
        groups[label]=dict(orders=int(mask.sum()),starts=int(mask.any(axis=1).sum()),
           gains=int((diff[mask]==1).sum()),losses=int((diff[mask]==-1).sum()),
           timely={k:int(y[k][mask].sum()) for k in ARMS},
           peer_exposure=int((a['private'][:,:,1][mask]>=0).sum()))
        stats.extend([(diff*mask).sum(axis=1),mask.sum(axis=1)])
    stats.append((v['private']-v['masked']).mean(axis=1))
    for k,l in [('private','masked'),('private','fixed'),('private','recency'),('clean','masked')]:
        stats.append((y[k]-y[l]).mean(axis=1))
    w=np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1/n),size=20000)))
    z=w@np.column_stack(stats)
    assert (z[:,[1,3,5]]>0).all()
    p,l=100*z[:,0]/z[:,1],100*z[:,2]/z[:,3]
    effects=np.column_stack((p,l,p-l,z[:,6]/n,100*z[:,7:]/n,100*z[:,4]/z[:,5]))
    return dict(groups=groups,arms=result),effects

def main():
    raw=(HERE/'paired.jsonl.gz').read_bytes()
    rows=[json.loads(line) for line in gzip.decompress(raw).splitlines()]
    key=sha((HERE/'protocol.json').read_bytes())
    assert all(s['lock']==key for s in rows)
    assert [(s['area'],s['seed']) for s in rows]==[(a,8500000+10000*a+i) for a in range(2) for i in range(256)]
    out=dict(archive_sha256=sha(raw),protocol=key,distinct_policy_rollouts=sum(s['simulations'] for s in rows),layouts={})
    names=['peer','local','interaction','volume','all','private_minus_fixed','private_minus_recency','clean_minus_masked','none']
    rng=np.random.default_rng(8512094)
    vals=[]
    for a in (0,1):
        sub=[s for s in rows if s['area']==a]
        item,z=score(sub,Map(a,False),rng)
        item['pointwise']={k:ci(z[:,i]) for i,k in enumerate(names)}
        out['layouts'][str(a)]=item
        vals.append(z)
    combined=(vals[0]+vals[1])/2
    out['simultaneous']={k:ci(combined[:,i],4) for i,k in enumerate(names[:4])}
    out['pointwise']={k:ci(combined[:,i]) for i,k in enumerate(names) if i>=4}
    (HERE/'results.json').write_bytes((json.dumps(out,indent=2,allow_nan=False)+'\n').encode())
    print(out['simultaneous'],out['pointwise'])
if __name__=='__main__':main()
