"""Public assignment, versioned sensor cache and packet-level policies for E12."""
import numpy as np
from scipy.optimize import linear_sum_assignment

ARMS=('masked','route','clean','fixed','recent','stale','perfect','accept')
N=20
def rng(seed,label):
    return np.random.default_rng([seed,label])

def public(seed,history):
    """No observations or inventory labels. Entries use half-second ticks."""
    idx=np.arange(N)
    last=np.full((N,N),-1,dtype=int)
    for t,b,j,c in history:
        assert 0<t<=296 and c in (0,1)
        last[j,b]=max(last[j,b],t)
    # Offer half the orders to recent viewers, without changing offered demand.
    pref=rng(seed,0).permutation(N)[:N//2]
    weights=rng(seed,1).random((N,N))
    weights[pref]+=np.where(last[pref]>=0,10000+last[pref],0)
    carriers=linear_sum_assignment(-weights)[1]
    own=last[idx,carriers]
    # Lexicographic coverage for orders without own sight, then all, then freshness.
    w=(last>=0)*(1_000_000*(own[:,None]<0)+10_000+last)
    w[idx,carriers]=-1_000_000_000
    route=linear_sum_assignment(-w)[1]
    fixed=(carriers+1)%N
    # Greedy last-seen: prioritize the newest edge globally, without prioritizing deficits.
    recent=np.full(N,-1,int)
    free=set(range(N))
    for _,j,b in sorted((-last[j,b],j,b) for j,b in zip(*np.where(last>=0)) if b!=carriers[j]):
        if recent[j]!=-1 or b not in free:continue
        if len(free)==2:
            other=next(iter(free-{b}))
            if any(i!=j and carriers[i]==other and recent[i]==-1 for i in idx):continue
        recent[j]=b
        free.remove(b)
    left=np.where(recent<0)[0]
    if len(left):
        avail=np.array(sorted(free))
        recent[left]=avail[linear_sum_assignment((carriers[left,None]==avail[None,:]).astype(int))[1]]
    for senders in (fixed,route,recent):
        assert set(senders)==set(idx) and (senders!=carriers).all()
    return last,carriers,dict(route=route,fixed=fixed,recent=recent)

def sense(seed,history,truth):
    """Snapshots at sight time. An explicit panel reading can confirm presence or absence."""
    stream=rng(seed,2)
    change=stream.random(N)<.4
    changed_at=np.where(change,stream.integers(-899,301,N),-1000)
    old=truth^change
    observations=np.full((N,N),-1,int)
    stamps=np.full_like(observations,-1)
    positive=np.full_like(observations,-1)
    hits=[]
    # Correlated misses within a single continuous view of a panel.
    groups={}
    noise=rng(seed,3)
    for t,b,j,c in history:
        prev,read=groups.get((b,j,c),(-5,False))
        if t!=prev+1:read=bool(noise.random()>=.1)
        groups[b,j,c]=(t,read)
        if not read:continue
        at=int(old[j] if t<changed_at[j] else truth[j])
        present=int(c==at)
        hits.append((t,b,j,c,present))
        if t>stamps[j,b]:
            observations[j,b]=c if present else 1-c
            stamps[j,b]=t
            positive[j,b]=present
    return old,changed_at,observations,stamps,positive,hits

def encode(symbol,u,v):
    if u<np.exp(2)/(np.exp(2)+2):return int(symbol)
    return [z for z in (-1,0,1) if z!=symbol][int(v>=.5)]

def choose(fallback,packet):
    # Accept a nonblank packet in both prediction groups, including a randomized blank.
    return np.where(packet<0,fallback,packet)

def rules(seed,history,truth):
    idx=np.arange(N)
    last,carrier,senders=public(seed,history)
    old,changed_at,seen,read_at,pos,hits=sense(seed,history,truth)
    local=seen[idx,carrier]
    base=np.where(local<0,old,local)
    u,v=rng(seed,4).random((2,N))
    # Noise indexed by order, common across private comparisons.
    out=dict(masked=base,stale=old,perfect=truth)
    radio={}
    for name,s in senders.items():
        contact=last[idx,s]
        scan=seen[idx,s]
        packet=np.array([encode(*z) for z in zip(scan,u,v)])
        # Same release at every slot, but suppress a symbol when the public route
        # precludes a view. The accept control also acts on those randomized blanks.
        out[name]=choose(base,np.where(contact>=0,packet,-1))
        if name=='route':
            out['accept']=choose(base,packet)
            out['clean']=choose(base,scan)
        radio[name]=np.column_stack((s,contact,read_at[idx,s],scan,packet,pos[idx,s])).tolist()
    # Labels available to the receiving carrier before transmission, independent of content.
    route=senders['route']
    contact=last[idx,route]>=0
    cls=np.where(local>=0,2,np.where(contact,1,0))
    meta=np.column_stack((carrier,old,changed_at,last[idx,carrier],read_at[idx,carrier],local,cls,pos[idx,carrier]))
    assert set(ARMS)==set(out) and (np.array(list(out.values()))>=0).all()
    return carrier,{k:out[k].tolist() for k in ARMS},dict(meta=meta.tolist(),radio=radio,reads=len(hits))
