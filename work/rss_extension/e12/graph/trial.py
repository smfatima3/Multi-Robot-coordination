"""Trajectory sensing intervention on adapted Lay2Graph-MAPD input graphs."""
from network import N,Map
import math,random
from hashlib import sha256
from scipy.optimize import linear_sum_assignment

WARM,AGE,LAG=60,30,2
RADIUS,MISS,SWAP=3,.10,.012
DUE,END=55,100
ARMS=['masked','private','clean','fixed','recency','record','oracle','accept']
RANGE=range(N)

def stream(seed,key):
    return random.Random(sha256(f'graph12/{seed}/{key}'.encode()).digest())

def patrol(g,warm):
    """Two patrol stops per bot. Dispatch interrupts the patrol at 60 s."""
    at=g.starts[:]
    trace=[at]
    visited=[False]*N
    for t in range(WARM*g.unit):
        for i in RANGE:visited[i]|=at[i]==g.src[warm[i]]
        goal=[(g.sink if visited[i] else g.src)[warm[i]] for i in RANGE]
        at=g.reserve(at,goal,t)
        if (t+1)%g.unit==0:trace.append(at)
    return trace

def visible(g,u,heading,occupied):
    """Each unobstructed forward or side ray sees address panels along an aisle."""
    x,y=g.xy[u]
    hits=set()
    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
        if dx*heading[0]+dy*heading[1]<0:continue
        for k in range(1,RADIUS*g.unit+1):
            v=g.byxy.get((x+k*dx*g.delta,y+k*dy*g.delta))
            if v is None or v in occupied:break
            hits.add(v)
    return hits

def opportunities(g,trace,pairs):
    """Return public list of feasible exposures. Never sees inventory or sensor coins."""
    seen=[[[] for _ in RANGE] for _ in RANGE]
    headings=[(1,0)]*N
    prev=[set() for _ in RANGE]
    for t in range(1,WARM-LAG+1):
        occupied=set(trace[t])
        for i,node in enumerate(trace[t]):
            x,y=g.xy[node];a,b=g.xy[trace[t-1][i]]
            if (x,y)!=(a,b):headings[i]=(x-a,y-b)
            if t<WARM-AGE-1:continue
            now=visible(g,node,headings[i],occupied)
            valid=prev[i]&now
            if valid:
                for j,(p,q) in enumerate(pairs):
                    if p in valid or q in valid:
                        seen[j][i].append(t)
            prev[i]=now
    return seen

def history(seed):
    # A separate item per order. The stale record is the initial position.
    r=stream(seed,'stock')
    state=[[r.randrange(2)] for _ in RANGE]
    for t in range(1,WARM+1):
        for row in state:row.append(row[-1]^int(r.random()<SWAP))
    return state

def sense(schedule,positions,seed):
    rng=stream(seed,'sensor')
    out=[]
    for i,row in enumerate(schedule):
        readings=[]
        for opportunities in row:
            value,age=-1,-1
            for t in opportunities:
                if rng.random()>=MISS:
                    value,age=positions[i][t],WARM-t
            readings.append((value,age))
        out.append(readings)
    return out

def allocate(contacts,recency=False):
    # A derangement, including padded blanks. Every robot sends one packet.
    def weight(i,j):
        if i==j:return -10**9
        exposures=contacts[i][j]
        if not exposures:return 0
        freshness=AGE-(WARM-exposures[-1])+1
        if recency:return freshness
        return 100000*int(not contacts[i][i])+1000+freshness
    matrix=[[weight(i,j) for j in RANGE] for i in RANGE]
    _,idx=linear_sum_assignment(matrix,maximize=True)
    assert sorted(idx)==list(RANGE) and all(i!=j for i,j in enumerate(idx))
    return idx.tolist()

def rr(symbol,coins):
    keep,alt=coins
    if keep<math.exp(2)/(math.exp(2)+2):return symbol
    return [k for k in (-1,0,1) if k!=symbol][int(alt>=.5)]

def decide(personal,record,admit,packet):
    if admit and packet!=-1:return packet
    return personal if personal!=-1 else record

def inputs(g,seed):
    rng=stream(seed,'manifest')
    ids=rng.sample(range(len(g.src)),2*N)
    warm,jobs=ids[:N],ids[N:]
    pairs=[]
    for j in jobs:
        first=g.src[j]
        second=rng.choice(g.src)
        while second==first:second=rng.choice(g.src)
        pairs.append((first,second))
    return warm,jobs,pairs

def deliver(g,at,pairs,sinks,choices,truth):
    """Only a physical check reveals if the carrier must go to the other address."""
    goal=[pairs[i][choices[i]] for i in RANGE]
    first=[-1]*N;pickup=[-1]*N;service=[-1]*N
    recovery=[0]*N;waiting=[0]*N;distance=[0]*N
    xy=[at]
    for k in range(END*g.unit+1):
        for i,u in enumerate(at):
            if u!=goal[i]:continue
            if first[i]==-1:
                first[i]=k
                # The only inventory test in the router, called at the chosen address.
                if choices[i]!=truth[i]:
                    goal[i]=pairs[i][1-choices[i]]
                    continue
            if pickup[i]==-1:
                pickup[i]=k
                goal[i]=sinks[i]
            if u==sinks[i] and service[i]==-1:
                service[i]=k
                goal[i]=g.starts[i]
        if k==END*g.unit:break
        nxt=g.reserve(at,goal,k)
        for i in RANGE:
            if service[i]>=0:continue
            if at[i]==nxt[i]:waiting[i]+=1
            else:
                distance[i]+=1
                if first[i]>=0 and pickup[i]<0:recovery[i]+=1
        at=nxt
        if (k+1)%(5*g.unit)==0 and k+1<=60*g.unit:xy.append(at)
    result=[]
    for i in RANGE:
        ticks=service[i] if service[i]>=0 else END*g.unit
        assert waiting[i]+distance[i]==ticks
        if choices[i]==truth[i]:assert recovery[i]==0 and first[i]==pickup[i]
        if service[i]>=0:assert 0<=first[i]<=pickup[i]<=service[i]
        def seconds(t):return t*g.delta if t>=0 else -1
        row=list(map(seconds,(first[i],pickup[i],service[i],distance[i],recovery[i],waiting[i])))
        row.extend(frame[i] for frame in xy)
        result.append(row)
    return result

def run(g,seed):
    warm,jobs,pairs=inputs(g,seed)
    trace=patrol(g,warm)
    public=opportunities(g,trace,pairs)
    routes=allocate(public)
    recent=allocate(public,True)
    fixed=list(range(1,N))+[0]
    state=history(seed)
    truth=[p[-1] for p in state]
    record=[p[0] for p in state]
    readings=sense(public,state,seed)
    rng=stream(seed,'radio')
    coins=[(rng.random(),rng.random()) for _ in RANGE]
    row=dict(area=g.area,seed=seed,patrol_orders=warm,orders=jobs,pairs=pairs,at=trace[-1],
             own=[readings[i][i] for i in RANGE],truth=truth,record=record,arms={})
    row['group']=['local' if readings[i][i][0]!=-1 else 'peer' if public[i][routes[i]] else 'none' for i in RANGE]
    row['own_opportunity']=[WARM-public[i][i][-1] if public[i][i] else -1 for i in RANGE]
    cache={}
    for arm in ARMS:
        tx=recent if arm=='recency' else fixed if arm=='fixed' else routes
        info=[]
        for i,s in enumerate(tx):
            value,age=readings[i][s]
            geo=WARM-public[i][s][-1] if public[i][s] else -1
            if arm in ('fixed','private','recency','accept'):packet=rr(value,coins[s])
            elif arm=='clean':packet=value
            else:packet=-1
            if arm=='oracle':choice=truth[i]
            elif arm=='record':choice=record[i]
            else:choice=decide(readings[i][i][0],record[i],geo>=0 or arm=='accept',packet)
            info.append([s,geo,value,age,packet,choice])
        choices=tuple(q[5] for q in info)
        if choices not in cache:
            cache[choices]=deliver(g,trace[-1],pairs,[g.sink[j] for j in jobs],choices,truth)
        row['arms'][arm]=[a+b for a,b in zip(info,cache[choices])]
    row['simulations']=len(cache)
    return row
