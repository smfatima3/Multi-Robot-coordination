"""E13 paired evaluation. Reuse the exact E12 native interface and sensor model."""
from pathlib import Path
import sys, json, tempfile, gzip, argparse, time, platform
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy
from build import trial
HOME=Path(__file__).resolve().parent
sys.path.insert(1,str(HOME.parent/'e12'))
import runner, policy
from runner import Engine, pack, sha, compressed, write

def revised_rules(seed,history,truth):
    carriers,base,info=policy.rules(seed,history,truth)
    local=[m[5] for m in info['meta']]
    def protect(arm):
        return [x if x>=0 else y for x,y in zip(local,base[arm])]
    arms=dict(masked=base['masked'],priority=protect('route'),route=base['route'],
              recent=protect('recent'),fixed=protect('fixed'),clean=protect('clean'),
              old_recent=base['recent'])
    for i,m in enumerate(info['meta']):
        assert arms['priority'][i]==arms['masked' if m[6]==2 else 'route'][i]
        assert m[6]==(2 if m[5]>=0 else int(info['radio']['route'][i][1]>=0))
    return carriers,arms,info

def design():
    return [(m,91300000+m*10000+i) for i in range(384) for m in (3,4)]

def lock(build,create=False):
    names=['plan.md','native.py','build.py','../raw/build.py']+[
        '../e12/'+f for f in ('Trial.cs','upstream.sha256','policy.py','runner.py','plan.md')]
    files={k:sha((HOME/k).read_bytes().replace(b'\r\n',b'\n')) for k in names}
    b=json.loads((build/'build.json').read_bytes())
    assert b['source']==sha(trial()) and b['builder']==files['build.py']
    assert b['upstream']==(HOME.parent/'e12/upstream.sha256').read_text().strip()
    p=HOME/'protocol.json'
    info=dict(files=files,adapter=b['source'],upstream=b['upstream'],starts=sha(pack(design())))
    if create and not p.exists():
        write(p,pack(dict(**info,runtime=b['runtime'],compiler=b['compiler'],
                         python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)))
    saved=json.loads(p.read_bytes())
    assert all(saved[k]==v for k,v in info.items())
    return sha(p.read_bytes())

def simulate(e,m,s,key):
    previous=runner.rules
    try:
        runner.rules=revised_rules
        b=runner.play(e,m,s)
    finally:
        runner.rules=previous
    b['lock']=key
    # Retain paired observer tracks on the main contrast without mutating cached runs.
    for name,a in b['arms'].items():
        if name not in ('masked','priority'):
            b['arms'][name]={k:v for k,v in a.items() if k!='xy'}
    return b

def chunk(args):
    build,folder,key,tasks=args
    counts=0
    with tempfile.TemporaryDirectory(dir=build) as d:
        e=Engine(build,d)
        try:
            for m,s in tasks:
                p=folder/(str(s)+'.gz')
                if not p.exists():
                    row=simulate(e,m,s,key)
                    write(p,compressed(pack(row)))
                else:
                    row=json.loads(gzip.decompress(p.read_bytes()))
                    assert (row['map'],row['seed'],row['lock'])==(m,s,key)
                counts+=row['simulations']
        finally:
            e.close()
    return counts

def main():
    if not __debug__:raise ValueError('Assertions required')
    ap=argparse.ArgumentParser()
    ap.add_argument('build',type=Path)
    ap.add_argument('action',choices=['lock','run','replay'])
    ap.add_argument('--workers',type=int,default=3)
    a=ap.parse_args()
    build=a.build.resolve()
    key=lock(build,a.action=='lock')
    tasks=design()
    print(a.action,len(tasks),key,flush=True)
    if a.action=='lock':return
    out=HOME/'paired.jsonl.gz'
    if a.action=='replay':
        with gzip.open(out) as f,tempfile.TemporaryDirectory(dir=build) as d:
            e=Engine(build,d)
            try:
                for m,s in tasks[:4]:
                    assert json.loads(next(f))==simulate(e,m,s,key)
                    print('Replayed exactly',m,s,flush=True)
            finally:e.close()
        return
    folder=build/key
    folder.mkdir(exist_ok=True)
    start=time.monotonic()
    step=32
    batches=[(build,folder,key,tasks[i:i+step]) for i in range(0,len(tasks),step)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        total=0
        for k,count in enumerate(pool.map(chunk,batches),1):
            total+=count
            print(k*step,'starts',total,'distinct shifts',round(time.monotonic()-start,1),'s',flush=True)
    tmp=out.with_suffix('.tmp')
    with tmp.open('wb') as stream,gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0,compresslevel=6) as f:
        for m,s in tasks:
            data=gzip.decompress((folder/(str(s)+'.gz')).read_bytes())
            row=json.loads(data)
            assert (row['map'],row['seed'],row['lock'])==(m,s,key)
            f.write(data+b'\n')
    tmp.replace(out)
    print(sha(out.read_bytes()),out.stat().st_size)
if __name__=='__main__':main()
