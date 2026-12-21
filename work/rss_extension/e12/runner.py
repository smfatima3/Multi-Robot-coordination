"""Batched .NET adapter. Release decisions never see simulator reservation objects."""
import json, sys, hashlib, subprocess, tempfile, time, gzip, os, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from policy import rules, N, ARMS

HOME=Path(__file__).resolve().parent
def pack(a):
    return json.dumps(a,separators=(',',':'),allow_nan=False,sort_keys=True).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def write(path,blob):
    temp=path.with_suffix('.tmp')
    temp.write_bytes(blob)
    temp.replace(path)
def compressed(b):
    return gzip.compress(b,compresslevel=5,mtime=0)
def lock(build):
    b=json.loads((build/'build.json').read_bytes())
    files=['Trial.cs','policy.py','runner.py','build.py','upstream.sha256','plan.md','score.py','../raw/build.py']
    entries={f:sha((HOME/f).read_bytes().replace(b'\r\n',b'\n')) for f in files}
    assert b['source']==entries['Trial.cs'] and b['builder']==entries['build.py']
    assert b['upstream']==(HOME/'upstream.sha256').read_text().strip()
    item=dict(inputs=entries,upstream=b['upstream'])
    file=HOME/'protocol.json'
    if not file.exists():write(file,pack(dict(**item,compiler=b['compiler'],runtime=b['runtime'])))
    saved=json.loads(file.read_bytes())
    assert all(saved[k]==v for k,v in item.items())
    return sha(file.read_bytes())

class Engine:
    def __init__(self,build,folder):
        rt=build/'rt/dotnet.exe'
        self.p=subprocess.Popen([str(rt) if rt.exists() else 'dotnet',str(build/'Trial.dll')],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=None,cwd=folder)
    def ask(self,cmd):
        self.p.stdin.write(pack(cmd)+b'\n')
        self.p.stdin.flush()
        while True:
            line=self.p.stdout.readline()
            if not line:raise RuntimeError(('native process stopped',cmd))
            if line.startswith(b'E12 '):return json.loads(line[4:])
    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=60)
        self.p.stdout.close()

def play(engine,layout,seed,repeat=False):
    head=[seed,layout,N]
    base=engine.ask(head)
    assert len(base['jobs'])==N and base['collisions']==0
    assert [base[k] for k in ('seed','map','n')]==head
    assert all(j[8]==-1 and j[10]==-1 for j in base['jobs'])
    assert len({x[0] for x in base['coords']})==2*N
    truth=np.array([j[4] for j in base['jobs']])
    carrier,arms,info=rules(seed,base['visible'],truth)
    block={k:base[k] for k in ('seed','map','n','digest','stations','coords','counts','visible')}
    block.update(**info,arms={})
    cache={}
    for arm,decision in arms.items():
        key=tuple(decision)
        if key in cache:
            block['arms'][arm]=cache[key]
            continue
        cmd=head+carrier.tolist()+decision
        trial=engine.ask(cmd)
        if repeat and arm in ('route','masked'):assert trial==engine.ask(cmd)
        assert all(trial[k]==base[k] for k in ('seed','map','n','digest','coords','stations'))
        assert trial['collisions']==0
        for i,j in enumerate(trial['jobs']):
            assert j[0]==N+i and j[1]==carrier[i] and j[2:5]==base['jobs'][i][2:5]
            assert j[5]==decision[i] and j[6:8]==[150,270]
            assert [x[0] for x in base['coords'][2*i:2*i+2]]==j[2:4]
            for k in (8,14,9,15,10,11):assert j[k]==-1 or 150<=j[k]<=300
            for k,h in zip((8,14,9,15,10),(14,9,15,10,11)):
                assert j[h]<0 or 150<=j[k]<=j[h]
            assert (j[9]<0)==(j[16]<0)
        assert len(trial['frames'])==21 and all([b[0] for b in fr]==list(range(N)) for fr in trial['frames'])
        # Only observed XY is retained. No carried pod IDs are given to the observer.
        xy=[[b[1:3] for b in fr] for fr in trial['frames']]
        cache[key]=dict(jobs=trial['jobs'],xy=xy,distance=trial['distance'],collisions=trial['collisions'])
        block['arms'][arm]=cache[key]
    block['simulations']=len(cache)
    return block

def chunk(args):
    build,folder,key,tasks,dev=args
    counts=[]
    with tempfile.TemporaryDirectory(dir=build) as d:
        e=Engine(build,d)
        try:
            for layout,seed in tasks:
                target=folder/(str(seed)+'.gz')
                if target.exists():
                    row=json.loads(gzip.decompress(target.read_bytes()))
                    assert row.get('lock')==key and row['seed']==seed and row['map']==layout
                else:
                    row=play(e,layout,seed,repeat=dev and seed%1000==0)
                    row['lock']=key
                    write(target,compressed(pack(row)))
                counts.append(row['simulations'])
        finally:e.close()
    return sum(counts)

def tasks(dev,size):
    if dev:return [(0,7500000+i) for i in range(size)]
    return [(m,7600000+1000*m+i) for i in range(size) for m in (1,2)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('build',type=Path)
    p.add_argument('action',choices=['dev','run','replay'])
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--size',type=int,default=12,help='development starts only')
    a=p.parse_args()
    build=a.build.resolve()
    dev=a.action=='dev'
    key='development' if dev else lock(build)
    name='development' if dev else 'paired'
    folder=build/name
    folder.mkdir(exist_ok=True)
    size=a.size if dev else json.loads((HOME/'size.json').read_bytes())['per_layout']
    todo=tasks(dev,size)
    out=HOME/(name+'.jsonl.gz')
    if a.action=='replay':
        records={q['seed']:q for q in [json.loads(line) for line in gzip.decompress(out.read_bytes()).splitlines()]}
        with tempfile.TemporaryDirectory(dir=build) as d:
            e=Engine(build,d)
            try:
                for layout,seed in todo[:4]:
                    b=play(e,layout,seed)
                    b['lock']=key
                    assert records[seed]==b,seed
                    print('Exact replay',seed)
            finally:e.close()
        return
    print(name,len(todo),'starts',a.workers,'workers',key,flush=True)
    start=time.monotonic()
    step=3 if dev else 8
    batches=[(build,folder,key,todo[i:i+step],dev) for i in range(0,len(todo),step)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        done=0
        for k,c in enumerate(pool.map(chunk,batches),1):
            done+=c
            print(min(k*step,len(todo)),'starts completed,',done,'distinct shifts,',round(time.monotonic()-start,1),'s',flush=True)
    data=[]
    for layout,seed in todo:
        blob=gzip.decompress((folder/(str(seed)+'.gz')).read_bytes())
        obj=json.loads(blob)
        assert obj['seed']==seed and obj['map']==layout and obj['lock']==key
        data.append(blob)
    raw=b'\n'.join(data)+b'\n'
    if out.exists():assert gzip.decompress(out.read_bytes())==raw
    else:write(out,compressed(raw))
    print('Verified',out.name,out.stat().st_size,sha(out.read_bytes()))
if __name__=='__main__':main()
