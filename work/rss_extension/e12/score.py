"""E12 fixed primary analysis and development-based precision target."""
from pathlib import Path
import numpy as np
import gzip,json,hashlib,sys,math
from statistics import NormalDist
from policy import ARMS,N
HERE=Path(__file__).resolve().parent
Z=NormalDist().inv_cdf(1-.025/4)
def load(name):
    raw=(HERE/(name+'.jsonl.gz')).read_bytes()
    return [json.loads(x) for x in gzip.decompress(raw).splitlines()],hashlib.sha256(raw).hexdigest()

def arrays(data):
    j={a:np.array([s['arms'][a]['jobs'] for s in data],np.int64) for a in ARMS}
    y={a:((x[:,:,10]>=0)&(x[:,:,10]<=x[:,:,7])).astype(int) for a,x in j.items()}
    group=np.array([s['meta'] for s in data])[:,:,6]
    v={a:(x[:,:,10]>=0).astype(int) for a,x in j.items()}
    diff=y['route']-y['masked']
    res=[]
    for k in (1,2):
        mask=group==k
        res.extend([(diff*mask).sum(1),mask.sum(1)])
    res.append((v['route']-v['masked']).sum(1)/N)
    return np.column_stack(res),group,j,y,v

def size():
    dev,digest=load('development')
    assert [s['seed'] for s in dev]==list(range(7500000,7500018))
    a=arrays(dev)[0]
    out=dict(development_sha256=digest,starts=len(dev),variables={})
    targets=[]
    for k,i in [('peer',0),('local',2)]:
        d,n=a[:,i],a[:,i+1]
        influence=(d-n*d.sum()/n.sum())/n.mean()
        var=float(np.var(influence,ddof=1))
        need=Z*Z*var/.02**2
        out['variables'][k]=dict(count=int(n.sum()),variance=var,starts_for_2pp=need)
        targets.append(need)
    out['per_layout']=int(max(64,16*math.ceil(max(targets)/32)))
    f=HERE/'size.json'
    raw=(json.dumps(out,indent=2)+'\n').encode()
    if f.exists():assert json.loads(f.read_bytes())==out
    else:f.write_bytes(raw)
    print(out)

def inference():
    rows,digest=load('paired')
    meta=json.loads((HERE/'size.json').read_bytes())
    n=meta['per_layout']
    lock=hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest()
    assert all(s['lock']==lock for s in rows)
    assert [(s['map'],s['seed']) for s in rows]==[(m,7600000+1000*m+i) for i in range(n) for m in (1,2)]
    out=dict(archive_sha256=digest,protocol=lock,paired_starts=len(rows),distinct_shifts=sum(s['simulations'] for s in rows),layouts={})
    samples=[]
    rng=np.random.default_rng(1230119)
    support=True
    names=['peer','local','interaction','volume','all','route_minus_fixed','route_minus_recent','clean_minus_masked','no_contact','both_contact']
    for m in (1,2):
        subset=[s for s in rows if s['map']==m]
        a,g,j,y,v=arrays(subset)
        contact=np.array([s['radio']['route'] for s in subset])[:,:,1]>=0
        diff=y['route']-y['masked']
        paired=[]
        for group in (g==1,g==2,g==0,(g==2)&contact):
            paired.extend([(diff*group).sum(1),group.sum(1)])
        data=np.column_stack(paired+[a[:,4],diff.mean(1),(y['route']-y['fixed']).mean(1),
                (y['route']-y['recent']).mean(1),(y['clean']-y['masked']).mean(1)])
        w=rng.multinomial(n,np.full(n,1/n),size=20000)
        z=np.vstack((np.ones(n),w))@data
        assert (z[:,[1,3,5]]>0).all()
        def effect(i):return np.divide(100*z[:,i],z[:,i+1],out=np.full(len(z),np.nan),where=z[:,i+1]>0)
        vals=np.column_stack((effect(0),effect(2),effect(0)-effect(2),z[:,8]/n,100*z[:,9:]/n,effect(4),effect(6)))
        samples.append(vals)
        cells={}
        for label,group in [('peer',g==1),('local',g==2),('none',g==0),('both',(g==2)&contact),('all',g>=0)]:
            count=int(group.sum())
            cell=dict(orders=count,starts=int(group.any(1).sum()),gains=int((diff[group]==1).sum()),
                      losses=int((diff[group]==-1).sum()),peer_opportunities=int(contact[group].sum()))
            cell['on_time']={k:int(y[k][group].sum()) for k in ARMS}
            cell['served']={k:int(v[k][group].sum()) for k in ARMS}
            cell['right_choice']={k:int((x[:,:,4]==x[:,:,5])[group].sum()) for k,x in j.items()}
            if label in ('peer','local'):
                support &= cell['starts']>=30 and cell['gains']+cell['losses']>0
            cells[label]=cell
        out['layouts'][str(m)]=dict(cells=cells,pointwise={k:ci(vals[:,i],1) for i,k in enumerate(names)})
    combined=(samples[0]+samples[1])/2
    out['simultaneous']={k:ci(combined[:,i],4) for i,k in enumerate(names[:4])}
    out['pointwise']={k:ci(combined[:,i],1) for i,k in enumerate(names) if i>=4}
    p,l,i,v=out['simultaneous'].values()
    out['criteria']=dict(peer=p[1]>2,local=l[1]>-2 and l[2]<2,interaction=i[1]>0,volume=v[1]>-.1,support=bool(support))
    out['success']=all(out['criteria'].values())
    (HERE/'results.json').write_bytes((json.dumps(out,indent=2,allow_nan=False)+'\n').encode())
    print(out['simultaneous'],out['criteria'],out['pointwise'])
def ci(vals,family):
    if not np.isfinite(vals).all():return None
    q=.025/family
    return [float(vals[0]),*np.quantile(vals[1:],[q,1-q]).tolist()]
if __name__=='__main__':
    if sys.argv[1:]==['size']:size()
    else:inference()
