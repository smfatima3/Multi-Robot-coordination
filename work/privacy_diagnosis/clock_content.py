"""Cross report frequency and number of coordinates on independent warehouse resets."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import FunctionType

import numpy as np

import analyse
import run as primary
from shelf_radio import ShelfRadio

HERE = Path(__file__).resolve().parent
DESIGN = json.loads((HERE/"clock_content_design.json").read_bytes())
OUT = HERE/"clock_content"
ARMS = [("masked","masked",0)]+[(f"{size}_{w}",size,w) for w in DESIGN["clock"] for size in DESIGN["payload"]]


class CleanPackets(ShelfRadio):
    def __init__(self,name,mechanism_seed,layout,releases):
        super().__init__("masked" if name=="masked" else "clean_slot",mechanism_seed,layout,releases)
        self.multiple = name=="all"

    def step(self,patches,t):
        reports,metrics = super().step(patches,t)
        if not self.multiple or t not in self.slots:
            return reports,metrics
        sent = [set(memory) for memory in self.memory]
        n = sum(len(s) for s in sent)
        metrics.update(nonblank=n,semantic_hits=n,genuine_nonblank=n)
        return [set().union(*(v for j,v in enumerate(sent) if j!=i)) for i in range(4)],metrics


def one_reset(seed):
    # Retain the byte-verified simulator entry point. Only its radio factory,
    # output directory and provenance callbacks are different for this study.
    hashes=dict(primary.source_receipt())
    for name in ("clock_content.py","clock_content_design.json"):
        p=HERE/name
        hashes[p.relative_to(primary.ROOT).as_posix()]=primary.digest(p.read_bytes())
    env=dict(vars(primary),HERE=OUT,ShelfRadio=CleanPackets,source_receipt=lambda:hashes)
    episode=FunctionType(primary.run_episode.__code__,env)
    return [episode("heldout",seed,a,f,w) for a,f,w in ARMS]


def main():
    assert __debug__
    (OUT/"runs/heldout").mkdir(parents=True,exist_ok=True)
    first,last=DESIGN["seeds"]
    seeds=list(range(first,last+1))
    assert set(seeds).isdisjoint(json.loads((HERE/"diagnosis_results.json").read_bytes())["seeds"])
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,_ in enumerate(pool.map(one_reset,seeds),1):
            if i%8==0:
                print(f"Clock/content: {i}/{len(seeds)} fresh resets",flush=True)
    keys=[a for a,_,_ in ARMS]
    ids,rows,_,manifest,map_hash=analyse.read_split(OUT,"heldout",keys,len(seeds))
    assert ids==seeds and map_hash==primary.digest(primary.HELDOUT.encode())
    paths={a:np.array([rows[s,a]["deliveries"] for s in seeds]) for a in keys}
    bootstrap=np.random.default_rng(70213).integers(len(seeds),size=(20000,len(seeds)))
    contrasts={}
    for a,b in [("all_500","one_5"),("all_500","all_5"),("one_500","one_5"),("all_500","one_500"),
                ("all_5","one_5")]+[(a,"masked") for a in keys if a!="masked"]:
        contrasts[f"{a} minus {b}"]=paths[a]-paths[b]
    contrasts["frequency by payload interaction"]=paths["all_500"]-paths["all_5"]-paths["one_500"]+paths["one_5"]
    result=dict(seeds=seeds,layout_sha=map_hash,deliveries={k:v.tolist() for k,v in paths.items()},
                totals={k:int(v.sum()) for k,v in paths.items()},effects={k:dict(mean=float(v.mean()),
                ci95=analyse.interval(v,bootstrap)) for k,v in contrasts.items()})
    (OUT/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    (OUT/"verification.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(result["totals"],result["effects"])


if __name__=="__main__":
    main()
