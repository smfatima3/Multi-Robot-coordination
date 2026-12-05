"""Modal CPU workers for the deadline studies. Only explicit research inputs are mounted."""
from pathlib import Path
import sys
import modal

HERE = Path(__file__).resolve().parent
app = modal.App("rss-private-rack-deadlines-clock-v2")
image = (modal.Image.debian_slim(python_version="3.13")
         .apt_install("libgl1", "libglu1-mesa")
         .pip_install("numpy==2.3.0","networkx==3.5","gymnasium==1.4.0","PyYAML==6.0.2","rware==2.0.0")
         .env({"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}))
if modal.is_local():
    from runner import inputs
    for name in inputs():
        image=image.add_local_file(HERE.parents[1]/name,remote_path="/mnt/rss/"+name)

@app.function(image=image,cpu=1.0,memory=768,max_containers=12,timeout=360,retries=1,scaledown_window=2,
              include_source=True)
def worker(task):
    sys.path.insert(0,"/mnt/rss/work/deadline_rss_v2")
    from runner import compute
    return compute(task)
