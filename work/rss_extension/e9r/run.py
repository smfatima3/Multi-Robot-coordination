"""E9R. Imports the previous simulator without editing it."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip, json, sys, time
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"rss_full"))
import study as s
import analyze as a
CAPS = (.5,1,2,4)
FIXED = ("fixed","late","early")
ACTIVE = ("pull","trigger")
MODES = FIXED+ACTIVE+("every",)
N = 64
FIRST = 5710000

def conditions(_, period):
    yield 'silent', period, 'masked', dict(schedule='silent', budget=0)
    for b in CAPS:
        for m in MODES:
            yield f"{m}_{b}", period, "all", dict(schedule=m, budget=b)

def simulate(seed,period,arm,opts):
    old = s.active.choose
    events = []
    def log(mode,t,*args):
        if mode == "silent":
            senders,q = set(),0
        elif mode == "early":
            senders,q = (set(range(4)) if t in (0,100) else set()),0
        else:
            senders,q = old(mode,t,*args)
        events.append([t,sorted(senders),q])
        return senders,q
    s.active.choose = log
    try:
        r=s.rollout(seed,period,arm,**opts)
    finally:
        s.active.choose=old
    if opts["schedule"]=="every":
        events=[[t,list(range(4)),0] for t in s.SLOTS]
    r["events"]=events
    if opts["schedule"]=="silent":
        r.setdefault("packets",0)
    return r

def row(pair):
    i,key=pair
    seed=FIRST+i
    period=(22,13)[i%2]
    arms={}
    for name,load,arm,opts in conditions(None,period):
        arms[name]=simulate(seed,load,arm,opts)
    assert len({(r["initial"],r["offered"],r["due"]) for r in arms.values()})==1
    return dict(seed=seed,period=period,study=91,lock=key,arms=arms)

def freeze():
    assert __debug__ and s.manifest()==a.LOCK
    names=[HERE/'plan.md', HERE/'run.py', s.HERE/'analyze.py']
    protocol=dict(original=a.KEY,files={p.name:s.digest(p.read_bytes().replace(b'\r\n',b'\n')) for p in names})
    p=HERE/'frozen.json'
    if not p.exists():
        p.write_bytes(s.encode(protocol))
    assert json.loads(p.read_bytes())==protocol
    return s.digest(s.encode(protocol))

def execute():
    key=freeze()
    # The silence intervention must give the same actions as the existing masked control.
    seed=9930700
    control=s.rollout(seed,22,'masked',budget=4)
    silent=simulate(seed,22,'masked',dict(schedule='silent',budget=0))
    assert silent["actions"]==control["actions"] and not silent["packets"]
    old=a.read(9)[0]
    a.audit(old)
    for m in ("pull","trigger"):
        r=simulate(old[0]["seed"],old[0]["period"],"all",dict(schedule=m,budget=4))
        del r["events"]
        assert r==old[0]["arms"][m]
    print("Original E9 ledger and both active replays verified. Silence matches masking.",flush=True)
    packed=HERE/'paired.jsonl.gz'
    if packed.exists():
        return
    path=HERE/'blocks'
    path.mkdir(exist_ok=True)
    def location(i):
        return path/f'{i:03d}.gz'
    pending=[]
    for i in range(N):
        if location(i).exists():
            prev=json.loads(gzip.decompress(location(i).read_bytes()))
            assert prev['lock']==key and prev['seed']==FIRST+i
        else:
            pending.append((i,key))
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k,r in enumerate(pool.map(row,pending),1):
            a.store(location(r["seed"]-FIRST),gzip.compress(s.encode(r),mtime=0))
            if k==1 or k%4==0 or k==len(pending):
                print(N-len(pending)+k,'of',N,round(time.monotonic()-start,1),'s',flush=True)
    a.store(packed,gzip.compress(b''.join(gzip.decompress(location(i).read_bytes())+b'\n' for i in range(N)),mtime=0))

if __name__=="__main__":
    execute()
