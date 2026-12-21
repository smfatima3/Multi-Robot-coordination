"""Counterfactual audit through the original E12 entry points. CPU only."""
from pathlib import Path
import argparse,sys,hashlib,gzip,json,tempfile
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'graph'))
from runner import Engine,lock,compressed,write,sha,pack
from policy import rules
import numpy as np

def source(graph):
    folder=ROOT/'graph' if graph else ROOT
    meta=json.loads((folder/'results.json').read_bytes())
    orig=folder/'paired.jsonl.gz'
    assert sha(orig.read_bytes())==meta['archive_sha256']
    raw=(folder/'protocol.json').read_bytes()
    assert sha(raw)==meta['protocol']
    names=json.loads(raw)['code' if graph else 'inputs']
    for k,h in names.items():assert sha((folder/k).read_bytes().replace(b'\r\n',b'\n'))==h
    rows=[json.loads(x) for x in gzip.decompress(orig.read_bytes()).splitlines()]
    assert all(s['lock']==sha(raw) for s in rows)
    assert len(rows)==(512 if graph else 224)
    return rows,meta['archive_sha256']

def choices(s,graph):
    if graph:
        local=[o[0] for o in s['own']]
        get=lambda key:[j[5] for j in s['arms'][key]]
        m=get('masked');d=get('private')
        assert all((q>=0)==(k=='local') for q,k in zip(local,s['group']))
    else:
        local=[o[5] for o in s['meta']]
        truth=np.array([j[4] for j in s['arms']['masked']['jobs']])
        carrier,arms,info=rules(s['seed'],s['visible'],truth)
        assert all(s[k]==v for k,v in info.items())
        for name,v in arms.items():
            assert [j[5] for j in s['arms'][name]['jobs']]==v
            assert [j[1] for j in s['arms'][name]['jobs']]==carrier.tolist()
        m=arms['masked'];d=arms['route']
    assert all(x<0 or x==m[i] for i,x in enumerate(local))
    p=[x if x>=0 else d[i] for i,x in enumerate(local)]
    l=[d[i] if x>=0 else m[i] for i,x in enumerate(local)]
    conflict=[i for i in range(20) if p[i]!=d[i]]
    allchoices=dict(M=m,D=d,P=p,L=l)
    for i in conflict:
        v=d.copy()
        v[i]=local[i]
        allchoices['drop'+str(i)]=v
    return allchoices,conflict

def row_data(s,graph,simulate):
    opts,touched=choices(s,graph)
    names={'M':'masked','D':'private' if graph else 'route'}
    cache={};ids={};paths={}
    for name,v in opts.items():
        k=tuple(v)
        if k not in cache:
            cache[k]=name
            original=names.get(name)
            if original:
                expected=s['arms'][original]
                if graph:expected=[j[6:] for j in expected]
                if touched:
                    got=simulate(v)
                    assert got==expected,(s['seed'],name,'original mismatch')
                rec=expected
            else:
                assert touched
                rec=simulate(v)
            # Store every service event and translated time for new vectors only.
            if not original:
                paths[name]=dict(choice=v,events=[r[:6] for r in rec] if graph else rec['jobs'],
                                 digest=sha(pack(rec)))
        ids[name]=cache[k]
    return dict(seed=s['seed'],changed=touched,refs=ids,new=paths)

def native_worker(task):
    build,folder,batch,stamp=task
    with tempfile.TemporaryDirectory(dir=build) as d:
        engine=Engine(build,d)
        try:
            for s in batch:
                prefix=[s['seed'],s['map'],20]
                target=folder/(str(s['seed'])+'.gz')
                if target.exists():
                    rec=json.loads(gzip.decompress(target.read_bytes()))
                    assert rec['stamp']==stamp and rec['seed']==s['seed']
                    continue
                warm=engine.ask(prefix)
                assert all(warm[k]==s[k] for k in ('digest','counts','visible','coords','stations'))
                assert warm['collisions']==0
                carrier=[x[0] for x in s['meta']]
                def simulate(v):
                    x=engine.ask(prefix+carrier+v)
                    assert x['digest']==s['digest'] and x['collisions']==0
                    assert x['coords']==s['coords'] and x['stations']==s['stations']
                    for i,j in enumerate(x['jobs']):
                        assert (j[0],j[1],j[5],j[6],j[7])==(20+i,carrier[i],v[i],150,270)
                        assert j[2:5]==s['arms']['masked']['jobs'][i][2:5]
                        times=[j[k] for k in (8,14,9,15,10,11)]
                        assert times==sorted(times,key=lambda t:301 if t<0 else t)
                        assert all(150<=t<=300 or t==-1 for t in times)
                    xy=[[b[1:3] for b in f] for f in x['frames']]
                    assert len(xy)==21 and all([b[0] for b in f]==list(range(20)) for f in x['frames'])
                    return dict(jobs=x['jobs'],distance=x['distance'],xy=xy,collisions=0)
                rec=row_data(s,False,simulate)
                rec['stamp']=stamp
                write(target,compressed(pack(rec)))
        finally:engine.close()
    return len(batch)

def graph_run(rows):
    from trial import run,deliver
    from network import Map
    out=[]
    for a in (0,1):
        g=Map(a,False)
        for s in (x for x in rows if x['area']==a):
            original=run(g,s['seed'])
            assert json.loads(pack(original))=={k:v for k,v in s.items() if k!='lock'}
            def simulate(v):
                return deliver(g,s['at'],s['pairs'],[g.sink[j] for j in s['orders']],v,s['truth'])
            out.append(row_data(s,True,simulate))
        print('Graph',a,'replayed',len(out),flush=True)
    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('study',choices=['graph','native'])
    parser.add_argument('--build',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    graph=args.study=='graph'
    rows,origin=source(graph)
    inputs={f:sha((HERE/f).read_bytes().replace(b'\r\n',b'\n')) for f in ('design.md','replay.py')}
    stamp=sha(pack([inputs,origin]))
    if graph:
        records=graph_run(rows)
    else:
        b=args.build.resolve()
        assert lock(b)==rows[0]['lock']
        folder=b/stamp;folder.mkdir(exist_ok=True)
        subset=[s for s in rows if choices(s,False)[1]]
        print('Native starts requiring replay',len(subset),flush=True)
        tasks=[(b,folder,subset[i:i+4],stamp) for i in range(0,len(subset),4)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            total=0
            for n in pool.map(native_worker,tasks):
                total+=n;print('Reproduced',total,flush=True)
        records=[]
        for s in rows:
            if not choices(s,False)[1]:rec=row_data(s,False,None)
            else:
                rec=json.loads(gzip.decompress((folder/(str(s['seed'])+'.gz')).read_bytes()))
                assert rec.pop('stamp')==stamp
            records.append(rec)
    assert len(rows)==len(records) and [s['seed'] for s in rows]==[x['seed'] for x in records]
    info=dict(inputs=inputs,original=origin,records=records)
    target=HERE/(args.study+'.json.gz')
    raw=pack(info)
    if target.exists():assert gzip.decompress(target.read_bytes())==raw
    else:write(target,compressed(raw))
    print(args.study,len(records),'starts',sum(bool(x['changed']) for x in records),'changed',
          sum(len(x['new']) for x in records),'new vectors',sha(raw))
if __name__=='__main__':main()
