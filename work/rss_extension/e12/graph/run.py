"""Reproducible external comparison, development and control records kept separate."""
from network import Map, original,N,CACHE
from trial import run,ARMS
import sys,json,gzip,hashlib,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
def serialize(o):
    return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def save(path,b):
    if path.exists():
        if path.suffix=='.gz':assert gzip.decompress(path.read_bytes())==gzip.decompress(b)
        else:assert path.read_bytes()==b
    else:path.write_bytes(b)
def freeze(maps):
    code={k:sha((HERE/k).read_bytes().replace(b'\r\n',b'\n')) for k in ('fetch.py','../../scan_layouts.py','network.py','trial.py','run.py','plan.md','analyze.py')}
    inputs={f:checksum for g in maps for f,checksum in g.files.items()}
    item=dict(code=code,inputs=inputs,graphs=[dict(nodes=g.n,edges=sum(map(len,g.nbr))//2,area=g.area,grid_m=g.delta) for g in maps])
    raw=serialize(item)
    save(HERE/'protocol.json',raw)
    return sha(raw)
def main():
    start=time.monotonic()
    maps=[Map(a,dev) for dev in (True,False) for a in (0,1)]
    key=freeze(maps)
    print('lock',key,flush=True)
    controls=[original(g) for g in maps]
    save(HERE/'original.json',serialize(controls))
    print('Baseline',[(x['completed'],x['orders']) for x in controls],flush=True)
    for dev,count,first,step in [(True,8,8300000,1000),(False,256,8500000,10000)]:
        name='development' if dev else 'paired'
        archive=HERE/(name+'.jsonl.gz')
        folder=CACHE/key
        folder.mkdir(exist_ok=True)
        records=[]
        for area in (0,1):
            g=maps[area if dev else area+2]
            for i in range(count):
                seed=first+area*step+i
                tmp=folder/f'{seed}.gz'
                if tmp.exists():b=gzip.decompress(tmp.read_bytes())
                else:
                    row=run(g,seed)
                    assert len(row['truth'])==N and set(row['arms'])==set(ARMS)
                    if i==0:assert row==run(g,seed)
                    row['lock']=key
                    b=serialize(row)
                    part=tmp.with_suffix('.tmp')
                    part.write_bytes(gzip.compress(b,mtime=0))
                    part.replace(tmp)
                parsed=json.loads(b)
                assert parsed['lock']==key and parsed['seed']==seed and parsed['area']==area
                records.append(b)
                if (i+1)%64==0:print(name,area,i+1,round(time.monotonic()-start,1),'s',flush=True)
        save(archive,gzip.compress(b'\n'.join(records)+b'\n',mtime=0))
        print(name,len(records),sha(archive.read_bytes()),flush=True)
if __name__=='__main__':main()
