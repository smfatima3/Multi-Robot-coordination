"""Modal execution of the frozen RSS notebook entrypoints, two single-A100 workers."""
import concurrent.futures
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
import zipfile
from pathlib import Path

import modal

app=modal.App("rss-v8-coordination")
vol=modal.Volume.from_name("rss-v8-coordination-results",create_if_missing=True)
inp=Path("/opt/rss-inputs")
storage=Path("/rss-results")
image=(modal.Image.debian_slim(python_version="3.11")
       .apt_install("libgl1","libglu1-mesa","libgomp1")
       .pip_install("torch==2.6.0",index_url="https://download.pytorch.org/whl/cu124")
       .pip_install("numpy==2.2.6","scipy==1.15.3","pandas==2.2.3","PyYAML==6.0.2",
                    "gymnasium==1.4.0","rware==2.0.0","networkx==3.5","pyglet==1.5.31",
                    "matplotlib==3.9.4","pytest==8.3.5")
       .env({"PYTHONDONTWRITEBYTECODE":"1","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
       .add_local_dir(Path(__file__).parent/"inputs",remote_path="/opt/rss-inputs"))
base=dict(image=image,volumes={"/rss-results":vol},timeout=86400)
def put(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)

def extract():
    target=Path(tempfile.mkdtemp(prefix="rss-v8-"))
    archive=inp/"ICRA_experimentation_v8.zip"
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=="0fa92363f9d5e1713e6f8fcd420956bfd647392fd969fbcdfcedc1e4ad3cbcbc"
    with zipfile.ZipFile(archive) as z:
        assert all((target/n).resolve().is_relative_to(target) for n in z.namelist())
        z.extractall(target)
    return target/"icra_paper1_experiments",archive

def launch(args,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("x") as f:
        code=subprocess.run([sys.executable,"-B",*map(str,args)],stdout=f,stderr=subprocess.STDOUT).returncode
    if code:
        raise RuntimeError(f"{log.name} failed ({code}): {log.read_text()[-1800:]}")

@app.function(**base,gpu="A100",max_containers=2,cpu=4.0,memory=16384,scaledown_window=2)
def train_group(run,stage,seeds):
    import torch
    from importlib.metadata import version
    root,archive=extract()
    home=storage/run
    vol.reload()
    assert torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name()
    a=torch.ones((32,32),device="cuda",requires_grad=True)
    (a@a).sum().backward()
    torch.cuda.synchronize()
    assert torch.isfinite(a.grad).all()
    desc={"GPU":torch.cuda.get_device_name(),"kernel_forward_backward":"pass",
          "gpu_uuid":subprocess.check_output(["nvidia-smi","--query-gpu=uuid","--format=csv,noheader"],text=True).strip(),
          "versions":{k:version(k) for k in ("torch","numpy","rware","gymnasium","scipy","pandas","pyglet","PyYAML")},
          "training_seeds":seeds,"stage":stage}
    worker=home/"workers"/f"{stage}-{seeds[0]}.json"
    launch([root/"scripts/gpu_preflight.py"],home/"logs"/f"cuda-{stage}-{seeds[0]}.log")
    put(worker,desc);vol.commit()
    def one(seed):
        if stage=="clean":
            args=[inp/"train_clean.py","--root",root,"--archive",archive,"--out",home/"e1","--profile","full","--seed",seed]
        else:
            args=[inp/"no_peer_control.py","--root",root,"--archive",archive,"--harness",inp,"--reference",home/"e1",
                  "--out",home/"e2","--seed",seed]
        launch(args,home/"logs"/f"{stage}-{seed}.log")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(seeds)) as pool:
        jobs=[pool.submit(one,s) for s in seeds]
        pending=set(jobs)
        while pending:
            done,pending=concurrent.futures.wait(pending,timeout=55,return_when=concurrent.futures.FIRST_COMPLETED)
            vol.commit()
            for job in done:job.result()
    return desc

@app.function(**base,cpu=1.0,memory=4096,max_containers=8,scaledown_window=2)
def evaluate(run,seed):
    root,archive=extract()
    home=storage/run
    vol.reload()
    launch([inp/"evaluate_peers.py","--root",root,"--archive",archive,"--out",home/"e1","--profile","full","--seed",seed],home/"logs"/f"eval-{seed}.log")
    vol.commit()
    return seed

def phase2_effects(home,seeds):
    import csv
    import numpy as np
    from scipy import stats
    diffs=[]
    for seed in seeds:
        control=home/"e2/full"/str(seed)
        receipt=json.loads((control/"verified.json").read_text())
        assert receipt["realized_train_steps"]==2002944 and receipt["paired_episodes"]==32
        with (control/"evaluation/paired.csv").open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==32
        diffs.append(float(np.mean([int(r["live_minus_no_peer"])/500 for r in rows])))
    se=stats.sem(diffs)
    ci=list(stats.t.interval(.95,len(diffs)-1,loc=np.mean(diffs),scale=se)) if se>0 else [None,None]
    put(home/"e2/effects.json",dict(seeds=seeds,mean_paired_differences_per_step=diffs,mean=float(np.mean(diffs)),ci95=ci))

@app.function(**base,cpu=0.5,memory=2048)
def coordinate(run):
    home=storage/run
    home.mkdir(parents=True,exist_ok=False)
    seeds=list(range(6201,6209))
    def status(state,**details):
        put(home/"progress.json",dict(state=state,utc_unix=time.time(),**details));vol.commit()
        print(state,details,flush=True)
    try:
        status("preflight")
        root,_=extract()
        launch([inp/"check_events.py",root,home/"event_counter.json"],home/"logs/event-counter.log")
        put(home/"environment.json",dict(python=sys.version,packages=subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True).splitlines()))
        status("training E1",seeds=seeds)
        def train(stage):
            jobs=[train_group.spawn(run,stage,group) for group in (seeds[:4],seeds[4:])]
            ids=[c.object_id for c in jobs]
            put(home/(stage+"_calls.json"),ids);vol.commit()
            results=[c.get() for c in jobs]
            assert len({r["gpu_uuid"] for r in results})==2
            vol.reload()
        train("clean")
        status("evaluating E1")
        assert sorted(evaluate.map([run]*8,seeds))==seeds
        vol.reload()
        launch([inp/"summarize.py",home/"e1","full"],home/"logs/summary.log")
        armrows=json.loads((home/"e1/full/summary.json").read_text())["arms"]
        arms={r["arm"]:r for r in armrows}
        edges=sum(r["edges"] for r in armrows if r["arm"].startswith("private_"))
        useful=arms["clean_live"]["deliveries"]>0 and arms["clean_live"]["throughput"]>arms["random"]["throughput"]
        if edges:
            status("E1 complete; E2 withheld: private edge audit",private_edges=edges)
        elif useful:
            status("training E2")
            train("no_peer")
            phase2_effects(home,seeds)
            status("E1 and E2 complete")
        else:
            status("E1 complete; E2 withheld: clean competence screen failed",
                   clean_deliveries=arms["clean_live"]["deliveries"],random_deliveries=arms["random"]["deliveries"])
    except Exception as e:
        status("execution failed",error=str(e),trace=traceback.format_exc()[-4000:])
        raise
    finally:
        vol.reload()
        bundle=home/"evidence.zip"
        with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for f in sorted(home.rglob("*")):
                if f.is_file() and f!=bundle:z.write(f,f.relative_to(home))
        vol.commit()
    return json.loads((home/"progress.json").read_text())

def main():
    run="rss-20261201-"+uuid.uuid4().hex[:8]
    rec=Path(__file__).parent/"remote_handle.json"
    if rec.exists():raise FileExistsError("Existing launch handle; inspect before launching again.")
    with modal.enable_output(), app.run(detach=True):
        fc=coordinate.spawn(run)
        rec.write_text(json.dumps(dict(run=run,app_id=app.app_id,call_id=fc.object_id),indent=2))
        print(rec.read_text(),flush=True)
