"""Score the E13 archive using the two prespecified native interval families."""
from pathlib import Path
import gzip, json, platform, sys
from collections import Counter
import numpy as np
from native import HOME, design, sha, pack, policy, revised_rules, write

ARMS=('masked','priority','route','recent','fixed','clean','old_recent')
GROUPS=('all','peer','local','none')
PRIMARY=('peer','local','interaction','volume')
SECONDARY=('route_all','route_local','recent_all','fixed_all','masked_all')
N_DRAWS=20000
SEED=1300319

def add(stats,group,metrics):
    stats.setdefault(group,Counter()).update(metrics)

def one(row,stats):
    """Order-level accounting and the sufficient statistics for one paired start."""
    r=row['arms']
    jobs={k:np.asarray(v['jobs']) for k,v in r.items()}
    truth=jobs['masked'][:,4]
    _,expected,info=revised_rules(row['seed'],row['visible'],truth)
    assert all(info[k]==row[k] for k in info) and set(jobs)==set(ARMS)
    assert len({tuple(v) for v in expected.values()})==row['simulations']
    assert all(jobs[k][:,5].tolist()==expected[k] for k in ARMS)
    meta=np.asarray(row['meta'])
    radio=np.asarray(row['radio']['route'])
    g=meta[:,6]
    def due(t,by=270):
        return ((t>=150)&(t<=by)).astype(int)
    scores={k:due(j[:,10]) for k,j in jobs.items()}
    served={k:due(j[:,10],300) for k,j in jobs.items()}
    groups={'all':g>=0,'peer':g==1,'local':g==2,'none':g==0}
    p='priority'
    out={}
    for tag,mask in groups.items():
        n=int(mask.sum())
        out[tag]=n
        add(stats,tag,dict(n=n,starts=int(n>0),opportunity=int((mask&(radio[:,1]>=0)).sum()),
                           sender_read=int((mask&(radio[:,2]>=0)).sum()),
                           local_errors=int((mask&(g==2)&(meta[:,5]!=truth)).sum())))
        for k in ARMS:
            j=jobs[k]
            good=j[:,5]==truth
            change=j[:,5]!=jobs[p][:,5]
            delta=scores[p]-scores[k]
            w,l=delta==1,delta==-1
            def count(test):
                return int((test[mask]).sum())
            d=dict(on_time=count(scores[k]),completed=count(served[k]),closure=count(due(j[:,11])),
                   first_correct=count(good),wins_P=count(w),losses_P=count(l),
                   same_choice_wins_P=count(~change&w),same_choice_losses_P=count(~change&l),
                   changes=count(change),corrected_P=count(change&~good),spoiled_P=count(change&good))
            add(stats,tag+'/'+k,d)
            out[k+'_'+tag]=d['wins_P']-d['losses_P']
        if tag=='local':
            assert (jobs[p][mask,5]==jobs['masked'][mask,5]).all()
        else:
            if tag!='all':assert (jobs[p][mask,5]==jobs['route'][mask,5]).all()
    out['volume']=int((served[p]-served['masked']).sum())
    add(stats,'fleet',dict(starts=1,distinct=row['simulations'],reads=row['reads'],exposures=len(row['visible'])))
    return out

def contrasts(d):
    def effect(k,g='all'):
        return 100*d[k+'_'+g]/d[g]
    assert all(np.all(d[g]>0) for g in ('peer','local','all'))
    peer,local=effect('masked','peer'),effect('masked','local')
    return dict(peer=peer,local=local,interaction=peer-local,volume=d['volume']/d['all'],
                route_all=effect('route'),route_local=effect('route','local'),
                recent_all=effect('recent'),fixed_all=effect('fixed'),masked_all=effect('masked'),
                clean_vs_masked=effect('masked')-effect('clean'))

def resample(rows,rng):
    keys=['all','peer','local','volume','masked_peer','masked_local','masked_all',
          'route_all','route_local','recent_all','fixed_all','clean_all']
    data=np.array([[x[k] for k in keys] for x in rows],dtype=np.float64)
    n=len(data)
    totals=np.empty((N_DRAWS+1,len(keys)))
    totals[0]=data.sum(axis=0)
    for i in range(0,N_DRAWS,250):
        take=rng.integers(0,n,(250,n))
        freq=np.bincount((np.arange(250)[:,None]*n+take).ravel(),minlength=n*250).reshape(250,n)
        totals[i+1:i+251]=freq@data
    return contrasts(dict(zip(keys,totals.T)))

def score():
    protocol=HOME/'protocol.json'
    lock=sha(protocol.read_bytes())
    assert json.loads(protocol.read_bytes())['starts']==sha(pack(design()))
    for k,h in json.loads(protocol.read_bytes())['files'].items():
        assert sha((HOME/k).read_bytes().replace(b'\r\n',b'\n'))==h,k
    path=HOME/'paired.jsonl.gz'
    rows={3:[],4:[]}
    stats={3:{},4:{}}
    with gzip.open(path) as f:
        for (m,s),line in zip(design(),f,strict=True):
            row=json.loads(line)
            assert (row['map'],row['seed'],row['lock'])==(m,s,lock)
            rows[m].append(one(row,stats[m]))
    combined={k:dict(stats[3][k]) for k in stats[3]}
    for k,d in combined.items():
        for key in d:d[key]+=stats[4][k][key]
    for g in GROUPS:
        for k in ARMS:
            a=combined[g+'/'+k]
            assert a['wins_P']-a['losses_P']==combined[g+'/priority']['on_time']-a['on_time']
            assert a['changes']==a['spoiled_P']+a['corrected_P']
    support=all(t[g]['starts']>=30 and t[g+'/masked']['wins_P']+t[g+'/masked']['losses_P']>0
                for t in stats.values() for g in ('peer','local'))
    rng=np.random.default_rng(SEED)
    v=[resample(rr,rng) for rr in rows.values()]
    effects={}
    for k in v[0]:
        draws=(v[0][k]+v[1][k])/2
        size=4 if k in PRIMARY else 5 if k in SECONDARY else 1
        q=.025/size
        lo,hi=np.quantile(draws[1:],[q,1-q],method='linear')
        effects[k]=dict(estimate=draws[0],lo=lo,hi=hi,se=draws[1:].std(ddof=1),
                        family_size=size,maps=[a[k][0] for a in v])
    decisions=dict(peer=effects['peer']['lo']>2,
        local=effects['local']['lo']>-2 and effects['local']['hi']<2,
        interaction=effects['interaction']['lo']>0,volume=effects['volume']['lo']>-.1)
    decisions={k:bool(b) for k,b in decisions.items()}
    return dict(protocol=lock,archive=sha(path.read_bytes()),starts=len(design()),seed=SEED,draws=N_DRAWS,
                support=support,decisions=decisions,confirmed=support and all(decisions.values()),
                superiority={k:bool(effects[k]['lo']>0) for k in SECONDARY},effects=effects,
                totals=combined,layouts=stats)

if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    ans=score()
    print('Support',ans['support'],'primary',ans['decisions'])
    for k,x in ans['effects'].items():
        print(k,*(round(x[t],6) for t in ('estimate','lo','hi')),x['maps'])
    data=(json.dumps(ans,indent=2,allow_nan=False)+'\n').encode()
    target=HOME/'results.json'
    if '--verify' in sys.argv:
        assert target.read_bytes()==data
        print('Exact score file match')
    else:write(target,data)
