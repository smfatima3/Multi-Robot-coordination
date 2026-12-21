"""Shared validation and paired resampling. No simulator installation needed."""
import gzip,json
from pathlib import Path
import numpy as np
import run as r

def load():
    assert __debug__
    key=r.frozen()
    blob=(r.HERE/'paired.jsonl.gz').read_bytes()
    blocks=[json.loads(l) for l in gzip.decompress(blob).splitlines()]
    for b,(n,seed) in zip(blocks,r.seeds(),strict=True):
        assert (b["n"],b["seed"],b["lock"])==(n,seed,key)
        rows=r.unpack(b)
        r.check_rows(rows,n,seed)
        for v in rows.values():
            assert all(j[11] in (r.SLACK,r.GAP+r.SLACK) for j in v['jobs'])
    return blocks,r.sha(blob)

def weights(blocks):
    rng=np.random.default_rng(5819123)
    w=np.zeros((20001,len(blocks)),float)
    w[0]=1
    for n in r.SIZES:
        idx=[i for i,b in enumerate(blocks) if b['n']==n]
        assert len(idx)==r.PAIRS
        w[1:,idx]=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),20000)
    return w/len(blocks)

def ci(z,family=1):
    q=.025/family
    lo,hi=np.quantile(z[1:],[q,1-q])
    return [float(z[0]),float(lo),float(hi)]

def fmt(t):
    return f'{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]'

def test(label,z,family,margin=0):
    interval=ci(z,family)
    return dict(contrast=label,interval=interval,threshold=margin,met=interval[1]>margin)

def header(items):
    return ['| Contrast | Estimate [simultaneous 95% interval] | Lower bound must exceed | Met |',
            '|---|---|---:|:---:|']+[f"| {v['contrast']} | {fmt(v['interval'])} | {v['threshold']} | {'Yes' if v['met'] else 'No'} |" for v in items]

def publish(study,report,lines):
    (r.HERE/(study+'.json')).write_bytes((json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode())
    (r.HERE/(study+'.md')).write_bytes(('\n'.join(lines)+'\n').encode())
    print('\n'.join(lines[:14]))
