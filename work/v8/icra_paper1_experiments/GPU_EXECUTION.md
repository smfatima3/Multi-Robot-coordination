# GPU execution update

Training and evaluation require CUDA and fail explicitly when CUDA is unavailable. There is no silent CPU fallback. Phase scripts run a CUDA matrix multiplication and backward-pass preflight on every selected GPU before experiments. The included notebook does the same. These probes detect incompatible PyTorch/GPU builds as well as missing GPUs.

JOBS_PER_GPU defaults to 2 in all phase launchers and the seed scheduler. The notebook explicitly sets it to 2. A queue of GPU slots enforces at most two concurrent seed jobs per GPU even when jobs finish at different times. CUDA_VISIBLE_DEVICES is respected; GPU_IDS can select only a subset of its identifiers when both are set.

Run after installing requirements and the package:

```bash
JOBS_PER_GPU=2 bash scripts/run_phase_a.sh
```

With several visible GPUs, two jobs are scheduled on each GPU. To select one GPU, set CUDA_VISIBLE_DEVICES to its scheduler-provided identifier. Do not override a cluster allocation.

The neural policy and PPO computations run on the GPU. RWARE stepping, Python context extraction, calibration LPs, statistics and plotting run on the CPU. Therefore low GPU utilization is possible and two jobs do not imply twice the speed. The environment count, seeds, precision and scientific protocol are unchanged.

Use your available H100. An RTX PRO 6000 Blackwell is another intended target when its PyTorch CUDA build passes preflight. Hardware memory specifications are not measurements of this package's memory use. No minimum VRAM requirement or relative speed is claimed because two-job peak memory and runtime have not been measured. Sources: https://www.nvidia.com/en-sg/data-center/h100/ and https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000-family/

Verification: scheduler behavior and CUDA refusal paths are tested using explicit control-flow mocks, not research results. Actual CUDA kernels and RWARE training must be verified on the user's GPU by the included preflight and experiment run. All RQ1 NO-GO and baseline-completeness stops remain.
