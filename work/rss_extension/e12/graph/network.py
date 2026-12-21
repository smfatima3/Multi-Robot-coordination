"""Square-grid Layer 1 adapter and one-tick collision-reserving controller."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
from collections import deque
from datetime import datetime as dt
from functools import lru_cache
from math import ceil
from fetch import CACHE,LAYOUTS,locate,sha256,json,gzip

N=20

class Map:
    def __init__(self,area,dev):
        files=json.loads((CACHE/'manifest.json').read_bytes())
        self.files={}
        def read(fragment):
            name,=[p for p in files if p.startswith(LAYOUTS[area]+'/') and fragment in p]
            b=gzip.decompress(locate(name).read_bytes())
            assert sha256(b).hexdigest()==files[name]
            self.files[name]=files[name]
            return json.loads(b)
        scale='0.5' if dev else '1'
        m=200 if dev else 500
        self.area=area
        self.unit=2 if dev else 1
        self.delta=1/self.unit
        graph=read(f'_dist_{scale}_grid.json')['layouts'][0]
        nodes=graph['nodes']
        self.n=len(nodes)
        ids={x['nodeId']:i for i,x in enumerate(nodes)}
        self.xy=[tuple(x['nodePosition'][c] for c in 'xy') for x in nodes]
        self.byxy={xy:i for i,xy in enumerate(self.xy)}
        assert len(self.byxy)==self.n==len(ids)
        self.nbr=[[] for _ in nodes]
        for edge in graph['edges']:
            i,j=ids[edge['startNodeId']],ids[edge['endNodeId']]
            assert edge['vehicleTypeEdgeProperties'][0]['maxSpeed']==1.0
            assert j not in self.nbr[i] and self.l1(i,j)==self.delta
            self.nbr[i].append(j)
            self.nbr[j].append(i)
        for i,(x,y) in enumerate(self.xy):
            cand={(x+a*self.delta,y+b*self.delta) for a,b in ((-1,0),(0,1),(0,-1),(1,0))}
            assert set(self.nbr[i])=={self.byxy[xy] for xy in cand if xy in self.byxy}
            self.nbr[i].sort()
        self.steps=[tuple(q+[i]) for i,q in enumerate(self.nbr)]
        assert min(self.dist(0))==0
        initial=read(f'_grid_{scale}_20_amr.json')
        self.starts=[ids[x['last_node_id']] for x in initial]
        assert len(self.starts)==len(set(self.starts))==N
        assert all(self.xy[i]==(x['AMRPosition']['x'],x['AMRPosition']['y']) for i,x in zip(self.starts,initial))
        data=read(f'_grid_{scale}_{m}_seed_')
        assert len(data)==m and len({r['orderId'] for r in data})==m
        self.src=[ids[r['sourceId']] for r in data]
        self.sink=[ids[r['sinkId']] for r in data]
        assert all(r['pickupTime']==r['dropoffTime']==0 for r in data)
        origin=dt.fromisoformat(data[0]['publishTime'])
        def time(r,f):return ceil((dt.fromisoformat(r[f])-origin).total_seconds()*self.unit)
        self.offered=[time(r,'publishTime') for r in data]
        self.due=[time(r,'dueTime') for r in data]
        assert self.offered==sorted(self.offered)
        assert all(y-x==86400*self.unit for x,y in zip(self.offered,self.due))

    def l1(self,i,j):
        x,y=self.xy[i]; a,b=self.xy[j]
        return abs(x-a)+abs(y-b)

    @lru_cache(maxsize=3000)
    def dist(self,dest):
        d=[-1]*self.n
        q=deque([dest]);d[dest]=0
        while q:
            u=q.popleft()
            for v in self.nbr[u]:
                if d[v]<0:
                    d[v]=d[u]+1
                    q.append(v)
        assert min(d)==0
        return d

    def reserve(self,at,target,step):
        # Plan one simultaneous tick. Priorities rotate by robot ID.
        # A robot may inherit priority if another robot needs its node.
        # In a blocked branch it stays and the caller tries a different edge.
        n=len(at)
        occupants={u:i for i,u in enumerate(at)}
        assert len(occupants)==n
        nxt=[None]*n
        taken=set()
        def request(i):
            u=at[i]; dist=self.dist(target[i])
            # Stable preferences for equally long alternatives.
            for v in sorted(self.steps[u],key=dist.__getitem__):
                if v in taken:continue
                j=occupants.get(v)
                if j is not None and nxt[j]==u:continue
                taken.add(v)
                nxt[i]=v
                if j is not None and j!=i and nxt[j] is None and not request(j):
                    # j blocked the contested cell by waiting on it.
                    continue
                return True
            nxt[i]=u
            taken.add(u)
            return False
        for k in range(n):
            i=(k+step)%n
            if nxt[i] is None:request(i)
        assert len(set(nxt))==n
        for i,v in enumerate(nxt):
            assert v in self.steps[at[i]]
            if v!=at[i] and v in occupants:assert nxt[occupants[v]]!=at[i]
        return nxt

def original(g):
    """Unmodified published orders, loaded round-robin at known release times."""
    m=len(g.src);idx=list(range(N));pending=[False]*N;done=[None]*m
    at=g.starts[:]
    # Idle robots can yield in a priority chain, then park at a home node.
    for step in range(1800*g.unit+1):
        targets=[]
        for i,u in enumerate(at):
            j=idx[i]
            while j<m and g.offered[j]<=step:
                if not pending[i] and u==g.src[j]:pending[i]=True
                if not pending[i] or u!=g.sink[j]:break
                assert done[j] is None
                done[j]=step
                pending[i]=False
                idx[i]+=N;j+=N
            if j>=m or g.offered[j]>step:targets.append(g.starts[i])
            else:targets.append(g.sink[j] if pending[i] else g.src[j])
        if min(idx)>=m:break
        at=g.reserve(at,targets,step)
    return dict(orders=m,completed=sum(x is not None for x in done),
                on_time=sum(x is not None and x<=g.due[i] for i,x in enumerate(done)),
                end_seconds=step*g.delta,times_ticks=done)
