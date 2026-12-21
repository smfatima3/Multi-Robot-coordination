"""Small CPU runner for the pinned simulation. Pilot data never enter the scored set."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip, hashlib, json, os, shutil, subprocess, tempfile, time
import numpy as np

HERE=Path(__file__).resolve().parent
MASTER=5800000
GAP,SLACK,END=150,120,300
SIZES=(20,50)
PAIRS=32
def arms():
    for cue in (50,80):
        yield f"l{cue}_masked", ("masked",cue,100)
        for p in (25,100):
            for m in ("private","clean"):
                yield f"l{cue}_p{p}_{m}", (m,cue,p)

def sha(s):
    return hashlib.sha256(s).hexdigest()

def encode(x):
    return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()

def source(file):
    return sha((HERE/file).read_bytes().replace(b'\r\n',b'\n'))

def simulate(build,seed,n,cells,full=False):
    runtime=build/'rt/dotnet.exe'
    cmd=[str(runtime) if runtime.exists() else 'dotnet',str(build/'Trial.dll')]
    inputs=''.join(f'{seed} {n} {mode} {local} {peer} {GAP} {SLACK} {END} {int(full)}\n'
                   for _,(mode,local,peer) in cells)
    with tempfile.TemporaryDirectory(dir=build) as scratch:
        p=subprocess.run(cmd,cwd=scratch,input=inputs,capture_output=True,text=True,timeout=600)
    if p.returncode!=0:
        raise ValueError((p.stderr+p.stdout[-500:])[:2000])
    rows={}
    # RAWSim-O also emits a text layout to stdout even with a null logger.
    results=[l for l in p.stdout.splitlines() if l.startswith('{"seed":')]
    for line,(name,spec) in zip(results,cells,strict=True):
        x=json.loads(line)
        assert x['seed']==seed and x['n']==n and (x['mode'],x['local'],x['peer'])==spec
        rows[name]=x
    return rows

def counts(x):
    j=np.array(x['jobs'])
    service,pickup,finished=j[:,14],j[:,13],j[:,15]
    return dict(dispatch=int(sum(j[:,12]>=0)), pickup=int(sum(pickup>=0)),
         service=int(sum(service>=0)),completed=int(sum(finished>=0)),
         on=int(sum((service>=0)&(service<=j[:,11]))),
         correct=int(sum(j[:,5]==j[:,9])), repeat=int(sum(j[:,17]>1)),
         collisions=x["collisions"], distance_m=x["distance"]/100,
         stations=len(set(j[:,16]) - {-1}))

def pilot(build,n,stock):
    controls=([('stock',('stock',50,100))] if stock else [])
    cells=dict(arms())
    controls.extend((name,cells[name]) for name in ('l50_masked','l50_p100_clean','l50_p100_private'))
    controls.append(('repeat',cells['l50_masked']))
    t=time.monotonic()
    rows=simulate(build,9981000+n,n,controls)
    print(n,'pilot elapsed',round(time.monotonic()-t,2),flush=True)
    for k,x in rows.items():
        print(k,counts(x),flush=True)
    assert rows['repeat']==rows['l50_masked'], 'determinism check'
    return {k:counts(x) for k,x in rows.items()}

def check_rows(rows,n,seed):
    assert set(rows)==set(dict(arms()))
    ref=None
    for name,spec in arms():
        r=rows[name]
        assert (r['mode'],r['local'],r['peer'])==spec
        assert (r['seed'],r['n'],r['gap'],r['slack'],r['end'])==(seed,n,GAP,SLACK,END)
        assert len(r['frames'])==21 and all(len(f)==n for f in r['frames'])
        assert len(r['jobs'])==2*n and len({j[z] for j in r['jobs'] for z in (3,4)})==4*n
        assert {p[0] for p in r['pos']} >= {j[z] for j in r['jobs'] for z in (3,4)}
        carriers=[b[0] for b in r['frames'][0]]
        assert len(set(carriers))==n
        assert all([b[0] for b in f]==carriers for f in r['frames'])
        fixed=[r['frames'][0],r['pos'],r['stations'],[j[:6]+j[10:12] for j in r['jobs']]]
        if ref is None:ref=fixed
        assert fixed==ref
        for i,j in enumerate(r["jobs"]):
            idx,robot,sender,p0,p1,tr,cue,scan,packet,sel,release,due,dispatch,pick,served,complete,st,attempts,visit,arrive=j
            assert idx==i and robot==carriers[i%n] and sender==carriers[(i+1)%n]
            assert release==i//n*GAP and due==release+SLACK<=END
            assert cue in (0,1) and tr in (0,1) and packet in (-1,0,1) and scan in (-1,tr)
            assert spec[2]!=100 or scan==tr
            assert sel==(packet if packet!=-1 else cue)
            if spec[0]=='masked':assert packet==-1
            if spec[0]=='clean':assert packet==scan
            assert cue==rows[f'l{spec[1]}_masked']['jobs'][i][6]
            assert (attempts>0)==(dispatch>=0)
            if dispatch>=0:assert release<=dispatch<=END
            if visit>=0:assert release<=dispatch<=visit<=END
            if pick>=0:assert release<=dispatch<=visit<=pick<=END
            if arrive>=0:assert 0<=pick<=arrive<=END
            if served>=0:assert 0<=pick<=arrive<=served<=END and st in {s[0] for s in r['stations']}
            if complete>=0:assert 0<=served<=complete<=END
    for p in (25,100):
        for mode in ('private','clean'):
            weak,good=[rows[f'l{l}_p{p}_{mode}']['jobs'] for l in (50,80)]
            assert all(w[7:9]==g[7:9] for w,g in zip(weak,good))
    a,b=(rows[f'l{l}_p100_clean'] for l in (50,80))
    assert a["frames"]==b["frames"] and a["distance"]==b["distance"]
    assert [j[9:] for j in a['jobs']]==[j[9:] for j in b['jobs']]

def save(p,data):
    tmp=p.with_suffix('.part')
    tmp.write_bytes(data)
    tmp.replace(p)

def worker(task):
    build,n,seed,key=task
    rows=simulate(build,seed,n,list(arms()))
    check_rows(rows,n,seed)
    # Deduplicate static layout and initial state within each start.
    base=rows['l50_masked']
    block=dict(n=n,seed=seed,lock=key,pos=base['pos'],stations=base['stations'],start=base['frames'][0])
    for x in rows.values():
        del x['pos'],x['stations']
        x['frames']=x['frames'][1:]
    block['rows']=rows
    return gzip.compress(encode(block),compresslevel=4,mtime=0)

def unpack(block):
    for x in block['rows'].values():
        x.update(pos=block['pos'],stations=block['stations'])
        x['frames']=[block['start']]+x['frames']
    return block['rows']

def frozen(build=None):
    fields={f:source(f) for f in ['Trial.cs','build.py','run.py','upstream.sha256','design.md']}
    file=HERE/'protocol.json'
    if not file.exists():
        save(file,encode(dict(inputs=fields,build=json.loads((build/'build.json').read_bytes()))))
    a=json.loads(file.read_bytes())
    assert a['inputs']==fields
    if build:
        b=json.loads((build/'build.json').read_bytes())
        for src,k in [('Trial.cs','source'),('build.py','builder')]:
            assert b[k]==sha((HERE/src).read_bytes())
        assert b['upstream']==a['build']['upstream']
    return sha(file.read_bytes())

def seeds():
    for i in range(PAIRS):
        for n in SIZES:yield n,MASTER+n*1000+i

def main():
    p=argparse.ArgumentParser()
    p.add_argument('build',type=Path)
    p.add_argument('operation',choices=['pilot','control','run','replay'])
    p.add_argument('--size',type=int,default=20,choices=SIZES)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    build=args.build.resolve()
    assert __debug__
    if args.operation in ('pilot','control'):
        pilot(build,args.size,args.operation=='control')
        return
    key=frozen(build)
    archive=HERE/'paired.jsonl.gz'
    if args.operation=='replay':
        for line in gzip.decompress(archive.read_bytes()).splitlines():
            block=json.loads(line)
            if block['seed']%1000 in (0,1):
                assert json.loads(gzip.decompress(worker((build,block['n'],block['seed'],key))))==block
                print('reproduced',block['seed'],flush=True)
        return
    assert not archive.exists()
    tmp=HERE/'checkpoints'
    tmp.mkdir(exist_ok=True)
    pending=[]
    loc=lambda seed:tmp/f"{seed}.gz"
    for n,seed in seeds():
        if not loc(seed).is_file(): pending.append((build,n,seed,key))
        else:
            x=json.loads(gzip.decompress(loc(seed).read_bytes()))
            assert (x["n"],x["seed"],x["lock"])==(n,seed,key)
    t=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(task,out) in enumerate(zip(pending,pool.map(worker,pending))):
            save(loc(task[2]),out)
            print('completed',2*PAIRS-len(pending)+i+1,'/',2*PAIRS,round(time.monotonic()-t,2),'s',flush=True)
    save(archive,gzip.compress(b''.join(gzip.decompress(loc(seed).read_bytes())+b'\n' for n,seed in seeds()),mtime=0))

if __name__=='__main__':
    main()
