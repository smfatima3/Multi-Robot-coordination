"""Cross-check paired ratios directly from integer start totals, using no analysis imports."""
from pathlib import Path
import numpy as np, gzip, json
h=Path('work/rss_extension/e13')
r=json.loads((h/'results.json').read_bytes())
effects=r['effects']
data={3:[],4:[]}
with gzip.open(h/'paired.jsonl.gz') as f:
 for line in f:
  b=json.loads(line)
  s=[]
  for z in [1,2,None]:
   ids=[i for i,m in enumerate(b['meta']) if z is None or m[6]==z]
   s.append(len(ids))
   for k in ('priority','masked','route','recent','fixed','clean'):
    s.append(sum(0<=b['arms'][k]['jobs'][i][10]<=270 for i in ids))
  for k in ('priority','masked'):
   s.append(sum(j[10]>=0 for j in b['arms'][k]['jobs']))
  data[b['map']].append(s)
rng=np.random.default_rng(1300319)
out=[]
for a in data.values():
 a=np.array(a)
 result=[a.sum(0)[None,:]]
 for i in range(100):
  result.append(a[rng.integers(0,len(a),size=(200,len(a)))].sum(axis=1))
 b=np.vstack(result).T
 def pp(i,j,d):return (b[i]-b[j])/b[d]*100.
 peer=pp(1,2,0);local=pp(8,9,7)
 out.append(np.array([peer,local,peer-local,(b[21]-b[22])/b[14],pp(15,17,14),pp(8,10,7),pp(15,18,14),pp(15,19,14),pp(15,16,14),pp(20,16,14)]))
for i,k in enumerate(['peer','local','interaction','volume','route_all','route_local','recent_all','fixed_all','masked_all','clean_vs_masked']):
 s=effects[k]
 x=(out[0][i]+out[1][i])/2
 p=.625 if i<4 else .5 if i<9 else 2.5
 expected=[s['estimate'],s['lo'],s['hi']]
 actual=[x[0],*np.percentile(x[1:],[p,100-p])]
 assert np.allclose(expected,actual,rtol=0,atol=1e-10), (k,actual,expected)
print('10/10 paired point estimates and intervals reproduced from raw integer totals.')
