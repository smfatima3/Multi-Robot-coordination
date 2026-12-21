"""Independent check of paired effects and simultaneous intervals for both studies.

Recreate group totals one order at a time. Use count-weighted averages directly
rather than the design-matrix implementation in the primary analysis.
"""
from pathlib import Path
import numpy as np
import gzip,json
BASE=Path(__file__).resolve().parent

def verify(graph):
    home=BASE/'graph' if graph else BASE
    data=[json.loads(r) for r in gzip.decompress((home/'paired.jsonl.gz').read_bytes()).splitlines()]
    results=json.loads((home/'results.json').read_bytes())
    generator=np.random.default_rng(8512094 if graph else 1230119)
    comparisons=[]
    for layout in ([0,1] if graph else [1,2]):
        values=[]
        for row in data:
            if row['area' if graph else 'map']!=layout:continue
            if graph:
                control=row['arms']['masked'];policy=row['arms']['private']
                deadline=55;field=8
                group=row['group']
            else:
                control=row['arms']['masked']['jobs'];policy=row['arms']['route']['jobs']
                deadline=270;field=10
                group=[('none','peer','local')[z[6]] for z in row['meta']]
            counts=[0]*7
            for a,b,label in zip(control,policy,group,strict=True):
                if label!='none':
                    start=0 if label=='peer' else 3
                    counts[start]+=int(a[field] in range(deadline+1))
                    counts[start+1]+=int(b[field] in range(deadline+1))
                    counts[start+2]+=1
                counts[6]+=int(b[field]>=0)-int(a[field]>=0)
            values.append(counts)
        n=len(values)
        assert n==(256 if graph else 112)
        reps=generator.multinomial(n,[1/n]*n,20000)
        matrix=np.array(values)
        samples=[]
        for part in np.array_split(np.vstack([np.ones(n,int),reps]),40):
            totals=np.sum(matrix[None,:,:]*part[:,:,None],axis=1)
            pa,pb,pn,la,lb,ln,v=totals.T
            p=100*(pb/pn-pa/pn)
            l=100*(lb/ln-la/ln)
            samples.append(np.column_stack((p,l,p-l,v/(n*20))))
        comparisons.append(np.concatenate(samples))
    avg=np.average(comparisons,axis=0)
    for j,label in enumerate(('peer','local','interaction','volume')):
        sample=avg[1:,j]
        estimates=[avg[0,j],*np.percentile(sample,[.625,99.375])]
        np.testing.assert_allclose(estimates,results['simultaneous'][label],rtol=0,atol=1e-10)
    print(home.name,'all 4 simultaneous intervals and point estimates matched')
if __name__=='__main__':
    verify(False)
    verify(True)
