"""Export the predefined matched starts, checking against compact archived observations."""
import sys,json,hashlib
from pathlib import Path
import run as r
import audit

def main(build,out):
    blocks,checksum=audit.load()
    out.mkdir(exist_ok=True,parents=True)
    conditions=dict(r.arms())
    for n in r.SIZES:
        seed=r.MASTER+1000*n
        block=next(x for x in blocks if x['seed']==seed)
        cells=[(k,conditions[k]) for k in ('l50_masked','l50_p100_private','l50_p100_clean')]
        replay=r.simulate(build,seed,n,cells,full=True)
        example=dict(n=n,seed=seed,seconds=r.END,source_sha256=checksum,stations=block['stations'],pods=block['pos'],arms={})
        for k,x in replay.items():
            frames=x['frames']
            assert len(frames)==r.END+1
            x['frames']=frames[:101:5]
            assert x==block['rows'][k],f'Native replay differs at {seed}, {k}'
            assert all([b[0] for b in f]==[b[0] for b in frames[0]] for f in frames)
            # A frame contains observed positions and the carried pod. Omit redundant robot IDs.
            reduced=[[b[1:] for b in f] for f in frames]
            example['ids']=[b[0] for b in frames[0]]
            example['arms'][x['mode']]=dict(jobs=x['jobs'],frames=reduced)
        data=r.encode(example)
        target=out/f'e10-{n}.json'
        target.write_bytes(data)
        print('Verified',n,len(data),hashlib.sha256(data).hexdigest())
if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
