"""Run a real CUDA forward/backward kernel on every selected GPU; no CPU fallback."""
from pathlib import Path
import os, subprocess, sys
from parallel_seeds import detect_gpu_ids
PROBE = """
import torch, json
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable: install CUDA-enabled PyTorch compatible with this GPU/driver')
x=torch.ones((256,256), device='cuda', requires_grad=True)
loss=(x@x).square().mean();loss.backward();torch.cuda.synchronize()
assert torch.isfinite(x.grad).all().item()
p=torch.cuda.get_device_properties(0)
print(json.dumps({'gpu':p.name,'memory_GiB':round(p.total_memory/2**30,2),
                 'torch':torch.__version__,'cuda_build':torch.version.cuda,
                 'kernel_forward_backward':'PASS'}),flush=True)
"""
def main():
    for gpu in detect_gpu_ids():
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=gpu
        print('CUDA preflight GPU='+gpu, flush=True)
        subprocess.run([sys.executable,'-c',PROBE],env=env,check=True)
if __name__=='__main__': main()
