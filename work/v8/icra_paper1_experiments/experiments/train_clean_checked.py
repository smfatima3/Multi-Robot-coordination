import argparse
from common import load_experiment_config,repo_path,completed_checkpoint
from icra_privacy.trainer import train
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);a=p.parse_args()
cfg=load_experiment_config(['configs/base.yaml','configs/method_clean.yaml'])
run=repo_path(f'results/phase_a/clean/seed_{a.seed:03d}')
if not completed_checkpoint(run/'checkpoint.pt',cfg):train(cfg,a.seed,run)
