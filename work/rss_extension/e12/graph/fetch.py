"""Fetch only the pinned inputs into a disposable compressed cache."""
from pathlib import Path
import gzip, json, sys, time
from hashlib import sha256
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from scan_layouts import PIN, ROOT
CACHE=HERE.parents[2]/'tmp12graph'
LAYOUTS=['Warehouse_35x21','Warehouse_35x21_with_bottlenecks']
PREFIX=ROOT.split(PIN+'/')[1]
TREE='https://api.github.com/repos/juknierim/Lay2Graph-MAPD-Framework/git/trees/'+PIN+'?recursive=1'

def locate(p):
    return CACHE/(p.split('/')[-1]+'.gz')

def get(url):
    for trial in range(3):
        try:
            with urlopen(url,timeout=45) as f:return f.read()
        except Exception:
            if trial==2: raise
            time.sleep(1+trial)

def fetch():
    from hashlib import sha1
    CACHE.mkdir(exist_ok=True)
    tree=json.loads(get(TREE))
    assert tree['sha']==PIN and not tree['truncated']
    entries={e['path'][len(PREFIX):]:e for e in tree['tree'] if e['type']=='blob' and e['path'].startswith(PREFIX)}
    keep=[]
    for area in LAYOUTS:
        group=sorted(p for p in entries if p.startswith(area+'/'))
        print(area,flush=True)
        for term in ['/lif_files/', '/system_state_files/','/order_files/']:
            values=[p for p in group if term in p and ((term!='/system_state_files/' or '20_amr' in p) and (term!='/order_files/' or '_fq_1.' in p))]
            print(term,len(values),[x.split('/')[-1] for x in values[:10]],flush=True)
            keep.extend(p for p in values if ('_grid' in p))
    names={}
    for p in keep:
        q=locate(p)
        b=gzip.decompress(q.read_bytes()) if q.exists() else get(ROOT+p)
        assert len(b)==entries[p]['size'] and sha1(b'blob %d\0'%len(b)+b).hexdigest()==entries[p]['sha']
        names[p]=sha256(b).hexdigest()
        if not q.exists(): q.write_bytes(gzip.compress(b,compresslevel=3,mtime=0))
    print(len(names),'inputs verified',flush=True)
    (CACHE/'manifest.json').write_text(json.dumps(names,indent=2))

if __name__=='__main__':fetch()
