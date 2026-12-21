"""Reconstruct the decision funnel, paired outcomes and intervention contrasts."""
import sys,json,gzip,hashlib,math,csv,io
from collections import Counter
from pathlib import Path
import numpy as np
from replay import HERE, ROOT, source, choices, sha

def describe(graph):
    study='graph' if graph else 'native'
    rows,src=source(graph)
    b=(HERE/(study+'.json.gz')).read_bytes()
    q=json.loads(gzip.decompress(b))
    assert q['original']==src
    for f,h in q['inputs'].items():assert sha((HERE/f).read_bytes().replace(b'\r\n',b'\n'))==h
    out=dict(original=src,replay_sha256=sha(b),starts=len(rows))
    groups=[];actual=[];events=[];items=[];layouts=[]
    extra=Counter()
    false=Counter()
    sourceinfo=Counter()
    before=[];after=[]
    individual=[]
    frequency=Counter()
    for s,x in zip(rows,q['records'],strict=True):
        assert s['seed']==x['seed']
        m=s['area'] if graph else s['map']
        layouts.append(m)
        labels=s['group'] if graph else [('none','peer','local')[o[6]] for o in s['meta']]
        groups.append(labels)
        opts,touched=choices(s,graph)
        frequency[len(touched)]+=1
        assert touched==x['changed'] and set(x['refs'])==set(opts)
        new=x['new']
        assert set(new)==set(x['refs'].values())-{'M','D'}
        for k,v in x['refs'].items():
            assert opts[k]==opts[v]
            if v in new:assert opts[v]==new[v]['choice']
        def start(arm):
            if graph:return [z[6:12] for z in s['arms'][arm]]
            return s['arms'][arm]['jobs']
        base={'M':start('masked'),'D':start('private' if graph else 'route')}
        def arms(a):
            name=x['refs'][a]
            ev=base[name] if name in base else new[name]['events']
            if a in base:assert ev==base[a]
            assert len(ev)==20
            if graph:
                assert all(z[3]+z[5]==(100 if z[2]==-1 else z[2]) for z in ev)
            else:
                assert all(z[5]==opts[a][i] and z[6:8]==[150,270] and z[1]==s['meta'][i][0] for i,z in enumerate(ev))
            return [z[2 if graph else 10] for z in ev]
        cutoff=55 if graph else 270
        def timely(a):
            return np.array([int(0<=t<=cutoff) for t in arms(a)])
        actual.append([opts[a] for a in 'MDPL'])
        events.append([arms(a) for a in 'MDPL'])
        truth=s['truth'] if graph else [j[4] for j in base['D']]
        items.append(truth)
        for i,cls in enumerate(labels):
            if cls!='local':continue
            if graph:
                local,age=s['own'][i]
                sender,geo,scan,rage,packet,choice=s['arms']['private'][i][:6]
                carrier=i
            else:
                carrier,_,_,_,at,local,_,_=s['meta'][i]
                age=150-at/2
                sender,geo,at,scan,packet,_=s['radio']['route'][i]
                rage=-1 if at==-1 else 150-at/2
                choice=opts['D'][i]
            assert local==opts['M'][i]==opts['P'][i]
            assert local>=0 and choice==opts['D'][i]
            assert choice==(packet if geo>=0 and packet!=-1 else local)
            assert (i in touched)==(choice!=local)
            right=truth[i]==local
            sourceinfo['local']+=1
            sourceinfo['local_correct']+=int(right)
            if geo<0:continue
            sourceinfo['exposed']+=1
            sourceinfo['read']+=int(scan>=0)
            sourceinfo['underlying_differs']+=int(scan>=0 and scan!=local)
            prob=(math.exp(2) if scan==1-local else 1)/(math.exp(2)+2)
            (before if right else after).append(prob)
            if packet<0:continue
            sourceinfo['nonblank']+=1
            sourceinfo['nonblank_local_right']+=int(right)
            sourceinfo['packet_right']+=int(packet==truth[i])
            if local==packet:continue
            category=('harm' if right else 'fix')
            cause='blank_to_address' if scan==-1 else ('randomized_flip' if scan!=packet else 'unchanged_scan')
            false[category+'_'+cause]+=1
            d=timely('D')
            alt='drop'+str(i)
            delta=d-timely(alt)
            individual.append(dict(layout=m,seed=s['seed'],order_index=i,carrier=carrier,sender=sender,local_age_s=age,
                 peer_age_s=rage,local=local,scan=scan,packet=packet,truth=truth[i],category=category,mechanism=cause,
                 masked=arms('M')[i],private=arms('D')[i],local_priority=arms('P')[i],
                 drop_only_this=arms(alt)[i],focal_delta=int(delta[i]),other_delta=int(delta.sum()-delta[i])))
    out['conflicts_by_start']=dict(sorted(frequency.items()))
    out['matched_counts']=dict(sourceinfo)
    out['causes']=dict(false)
    out['expected']={label:dict(mean=sum(p),sd=math.sqrt(sum(x*(1-x) for x in p))) for label,p in [('harm',before),('fix',after)]}
    out['individually_removed']={label:dict(Counter(r['focal_delta'] for r in individual if r['category']==label)) for label in ('harm','fix')}
    out['new_vectors']=sum(len(x['new']) for x in q['records'])
    f=io.StringIO()
    writer=csv.DictWriter(f,list(individual[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(individual)
    (HERE/(study+'_conflicts.csv')).write_bytes(f.getvalue().encode())
    labs=np.array(groups);layout=np.array(layouts)
    masks=dict(all=labs!='',local=labs=='local',peer=labs=='peer',none=labs=='none')
    times=np.array(events)
    choice=np.array(actual)
    truth=np.array(items)
    mask=masks['local']
    conflict=mask&(choice[:,0]!=choice[:,1])
    masks.update(disputed=conflict,unaffected_choice=mask&~conflict)
    assert int(conflict.sum())==len(individual)
    assert (choice[:,0][mask]==choice[:,2][mask]).all()
    assert (choice[:,1][~mask]==choice[:,2][~mask]).all()
    y=((times>=0)&(times<=cutoff)).astype(int)
    counts={}
    for g,idx in masks.items():
        counts[g]=dict(orders=int(idx.sum()),starts=int(idx.any(axis=1).sum()))
        for j,arm in enumerate('MDPL'):
            counts[g][arm]=dict(correct=int((choice[:,j]==truth)[idx].sum()),timely=int(y[:,j][idx].sum()),
                                 served=int((times[:,j][idx]>=0).sum()))
    out['counts']=counts
    seed=8512094 if graph else 1230119
    rng=np.random.default_rng(seed)
    weights=[]
    for m in sorted(set(layout)):
        ids=layout==m
        n=int(ids.sum())
        weights.append((ids,np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1/n),size=20000)))))
    out['effects']={}
    for label in ('D-M','P-M','P-D','D-P','L-M','D-L'):
        a,b=('MDPL'.index(x) for x in label.split('-'))
        diff=y[:,a]-y[:,b]
        tab={}
        for g,idx in masks.items():
            parts=[];maps=[]
            for ids,w in weights:
                numerator=(diff[ids]*idx[ids]).sum(1)
                den=idx[ids].sum(1)
                draws=w@np.stack((numerator,den),1)
                assert (draws[:,1]>0).all()
                parts.append(draws[:,0]/draws[:,1]*100)
                maps.append(dict(n=int(den.sum()),delta=int(numerator.sum()),pp=float(parts[-1][0])))
            effect=np.mean(parts,0)
            tab[g]=dict(net=int(diff[idx].sum()),gain=int((diff[idx]==1).sum()),loss=int((diff[idx]==-1).sum()),
                 pp=float(effect[0]),pointwise=np.quantile(effect[1:],[.025,.975]).tolist(),
                 se=float(effect[1:].std(ddof=1)),layouts=maps)
            if label=='D-M' and g in ('peer','local'):
                v=[float(effect[0]),*np.quantile(effect[1:],[.00625,.99375]).tolist()]
                record=ROOT/('graph' if graph else '')/'results.json'
                np.testing.assert_allclose(v,json.loads(record.read_bytes())['simultaneous'][g],atol=1e-10,rtol=0)
                tab[g]['original_simultaneous']=v[1:]
        out['effects'][label]=tab
    eff=out['effects']
    for g in masks:
        assert eff['D-M'][g]['net']==eff['D-P'][g]['net']+eff['P-M'][g]['net']
    for label in ['D-M','P-M','P-D']:
        print(study,label,'local',eff[label]['local'],'all',eff[label]['all'])
    print(out['matched_counts'],out['expected'],out['individually_removed'])
    return out

if __name__=='__main__':
    result={k:describe(k=='graph') for k in ('native','graph')}
    (HERE/'results.json').write_bytes((json.dumps(result,indent=2,allow_nan=False)+'\n').encode())
