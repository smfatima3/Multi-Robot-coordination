"""Export the first held-out start on each aisle layout for the public order explorer."""
import gzip,hashlib,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def render(row):
    left=row['arms']['masked']
    right=row['arms']['route']
    result=dict(seed=row['seed'],layout=row['map'],stations=row['stations'],orders=[])
    for i,(m,r) in enumerate(zip(row['meta'],row['radio']['route'])):
        bot=m[0]
        def trail(arm):
            j=arm['jobs'][i]
            assert j[1]==bot
            return dict(first=j[5],visit=j[14],pickup=j[9],service=j[10],arrival=j[15],path=[fr[bot] for fr in arm['xy']])
        def age(t):return (300-t)/2 if t>=0 else None
        result['orders'].append(dict(carrier=bot,peer=r[0],truth=left['jobs'][i][4],
            local_age=age(m[4]),opportunity_age=age(r[1]),peer_age=age(r[2]),local=m[5],scan=r[3],
            record=m[1],message=r[4],group=m[6],coords=row['coords'][2*i:2*i+2],
            masked=trail(left),private=trail(right)))
    return result
if __name__=='__main__':
    raw=(HERE/'paired.jsonl.gz').read_bytes()
    report=json.loads((HERE/'results.json').read_bytes())
    assert report['archive_sha256']==hashlib.sha256(raw).hexdigest()
    rows=[json.loads(z) for z in gzip.decompress(raw).splitlines()[:2]]
    assert [r['seed'] for r in rows]==[7601000,7602000]
    out=dict(source=report['archive_sha256'],starts=[render(r) for r in rows])
    Path(sys.argv[1]).write_bytes(json.dumps(out,separators=(',',':')).encode())
