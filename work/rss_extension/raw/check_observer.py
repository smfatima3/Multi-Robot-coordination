"""Independent vectorized verification, scoring squared distances with no event metadata."""
from pathlib import Path
import json,gzip,hashlib
import numpy as np

def predict(positions,xy):
    # [order,tick,dimension] and [order,candidate,dimension]
    assert positions.shape[2]==xy.shape[2]==2 and xy.shape[1]==2
    ds=((positions[:,:,None,:]-xy[:,None,:,:])**2).sum(axis=-1).min(axis=1)
    return (1+np.sign(ds[:,0]-ds[:,1]))*.5

def main():
    home=Path(__file__).resolve().parent
    report=json.loads((home/'e11.json').read_bytes())
    raw=(home/'paired.jsonl.gz').read_bytes()
    assert report['archive_sha256']==hashlib.sha256(raw).hexdigest()
    checks={}
    for l in gzip.decompress(raw).splitlines():
        x=json.loads(l)
        n=x['n']
        pos={i:[u,v] for i,u,v in x['pos']}
        for arm,a in x['rows'].items():
            jobs=np.array(a['jobs'][:n])
            locations=np.array([[pos[i],pos[j]] for i,j in jobs[:,3:5]])
            frames=np.array([x['start']]+a['frames'])
            assert np.all(frames[:,:,0]==jobs[:,1])
            path=frames[:,:,1:3].transpose(1,0,2).copy()
            guesses=[predict(path[:,:i],locations) for i in (6,11,21)]
            # Reversing candidate order must reverse the prediction, including ties.
            assert np.array_equal(1-guesses[-1],predict(path,locations[:,::-1]))
            guesses.append(np.where(jobs[:,8]<0,.5,jobs[:,8]))
            scores=1-np.abs(np.stack(guesses)-jobs[:,5])
            checks.setdefault((str(n),arm),[]).append(scores)
    for (n,k),ls in checks.items():
        all_scores=np.concatenate(ls,axis=1)
        r=report['totals'][n][k]
        assert np.allclose(100*all_scores.mean(axis=1),r['accuracy_pct'])
        assert np.array_equal((all_scores==.5).sum(axis=1),r['ties_or_blanks'])
        assert all_scores.shape==(4,r['requests'])
    assert len(checks)==20
    print('All 80 motion and packet estimates, tie counts and candidate reversals agree.')

if __name__=='__main__':main()
