"""Read the portable output, verify digests and regenerate descriptive results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def verify(folder):
    with (folder/"seed_metrics.csv").open(newline="",encoding="utf-8") as f:
        rows = {(int(r["training_seed"]),r["alternative"],r["stratum"]):r for r in csv.DictReader(f)}
    manifest=json.loads((folder/"provenance.json").read_text())
    records=[]
    collected={}
    ids=set()
    for seed in manifest["seeds"]:
        train_seed=seed["training_seed"]
        filename=folder/f"seed_{train_seed}_probabilities.npz"
        assert hashlib.sha256(filename.read_bytes()).hexdigest()==seed["probabilities_sha256"]
        with np.load(filename,allow_pickle=False) as z:
            assert not ids.intersection(z["episode_ids"].tolist())
            ids.update(z["episode_ids"].tolist())
            degree=z["degree"]
            live=z["live"]
            assert degree.shape == (500,8,4)
            for label in ("masked","shuffled"):
                alt=z[label]
                for probs in (live,alt):
                    np.testing.assert_allclose(probs.sum(-1),1,rtol=0,atol=1e-14)
                    assert (probs>0).all()
                # Sum of positive probability changes is an independent TV formula.
                tv=(live-alt).clip(min=0).sum(axis=-1)
                for name,selector in [("all",np.ones_like(degree,bool)),("empty",degree==0),
                                      ("nonempty",degree>0),("partial",(degree==1)|(degree==2)),("full",degree==3)]:
                    chosen=tv[selector]
                    row=rows[train_seed,label,name]
                    assert len(chosen)==int(row["decision_count"])
                    np.testing.assert_allclose(float(row["tv_sum"]),chosen.sum(),rtol=1e-12,atol=1e-10)
                    collected.setdefault((label,name),[]).append(chosen)
                changes=int(np.count_nonzero(live.argmax(-1)!=alt.argmax(-1)))
                assert changes==int(rows[train_seed,label,"all"]["argmax_changes"])
                records.append({"seed":train_seed,"alternative":label,"tv_mean":float(tv.mean()),"argmax_changes":changes})
    assert len(ids)==24 and len(rows)==30 and len(records)==6
    aggregate=[]
    for (label,name),parts in collected.items():
        observations=np.concatenate(parts)
        aggregate.append(dict(alternative=label,stratum=name,count=len(observations),
                              mean=float(observations.mean()),p95=float(np.quantile(observations,.95)),
                              maximum=float(observations.max())))
    return dict(all_checks="pass",seed_metrics=records,descriptive_by_decision=aggregate)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("results",type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.results),indent=2))
