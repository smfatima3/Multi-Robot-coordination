import csv
import hashlib
import itertools
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

root = Path('work')
evidence = root / 'evidence'
src = root / 'v8/icra_paper1_experiments'
diag = root / 'diagnostic'
sys.path.insert(0,str(src/'src'))
sys.path.insert(0,str(diag))
from evaluate_peers import shuffled_group
from icra_privacy.env import make_rware_env

def load(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

protocol = load(diag/'protocol.json')
pilot = protocol['pilot']
source_zip = Path('C:/Users/Dark/Downloads/ICRA_experimentation_v8.zip')
assert sha(source_zip) == protocol['v8_archive_sha256']
with zipfile.ZipFile(source_zip) as z:
    for n in z.namelist():
        rel = Path(n).relative_to('icra_paper1_experiments')
        if rel.suffix == '.py' or (rel.parts and rel.parts[0] == 'configs'):
            assert z.read(n) == (src/rel).read_bytes()

summary = {r['arm']: r for r in csv.DictReader((evidence/'pilot/arms.csv').open())}
counts = {a:Counter() for a in protocol['arms']}
train_summary = {}
replays = []
all_ids = set()
unique_initials = set()
for seed in pilot['training_seeds']:
    run = evidence/'pilot'/str(seed)
    train = run/'train'
    ident = load(run/'checkpoint_identity.json')
    ckpt = train/'checkpoint.pt'
    assert ident['checkpoint_sha256'] == sha(ckpt) and ident['seed'] == seed
    assert sha(train/'config.yaml') == ident['config_sha256']
    assert sha(diag/'train_clean.py') == ident['train_script_sha256']
    assert sha(diag/'common.py') == ident['common_sha256']
    assert sha(diag/'protocol.json') == ident['protocol_sha256']
    cfg = yaml.safe_load((train/'config.yaml').read_text())
    assert cfg['privacy']['enabled'] is False
    records = [json.loads(x) for x in (train/'episodes.jsonl').read_text().splitlines()]
    updates = [json.loads(x) for x in (train/'updates.jsonl').read_text().splitlines()]
    assert [r['global_environment_steps'] for r in updates] == list(range(1024,32769,1024))
    assert len(records)==64 and all(r['length']==500 for r in records)
    assert load(train/'status.json')['state'] == 'completed'
    data = torch.load(ckpt,map_location='cpu',weights_only=True)
    assert data['extra']['global_environment_steps']==32768 and data['extra']['seed']==seed
    assert all(torch.isfinite(p).all() for p in data['model_state'].values())
    train_summary[str(seed)] = sum(r['deliveries'] for r in records)
    ev = run/'evaluation'
    verified = load(ev/'verified.json')
    assert sha(diag/'evaluate_peers.py') == verified['eval_script_sha256']
    cap=verified['accountant']
    assert math.isclose(cap['epsilon_window'],cap['total_rho_window']+2*math.sqrt(cap['total_rho_window']*math.log(1/cap['delta'])))
    assert math.isclose(cap['total_rho_window'], 500*sum(2/s**2 for s in cap['layer_sigmas'].values()))
    pairs=list(itertools.combinations(range(4),2))
    starts = {}
    accumulated = {}
    for arm in protocol['arms']:
        arm_report=load(ev/f'{arm}.json')
        tracefile=ev/f'{arm}.npz'
        assert sha(tracefile)==arm_report['trace_sha256']
        with np.load(tracefile,allow_pickle=False) as tr:
            a=tr['action']; ds=tr['deliveries']; ids=tr['episode_ids']
            rng_ids=range(10000000 + seed*1000,10000000 + seed*1000 + 8)
            assert list(ids)==list(rng_ids) and a.shape == (500,8,4)
            assert ((a>=0)&(a<5)).all()
            accumulated[arm]=(a,ds)
            for j,row in enumerate(arm_report['episodes']):
                eid=int(ids[j])
                assert row['episode_seed']==eid and row['training_seed']==seed and row['deliveries']==ds[:,j].sum()
                starts.setdefault(eid,row['initial_state_sha256'])
                assert starts[eid]==row['initial_state_sha256']
                assert row['action_sha256']==hashlib.sha256(a[:,j].tobytes()).hexdigest()
                if arm.startswith('private_'):
                    assert row['noise_seed']==eid+20000000 and row['sender_releases']==500
            c=counts[arm]
            c['episodes']+=len(ids); c['steps']+=ds.size; c['deliveries']+=int(ds.sum())
            c['blocked_forward']+=int(tr['blocked_forward'].sum())
            c['noop_actions']+=int((a==0).sum())
            if arm != 'random':
                assert np.array_equal(a,tr[f'action_{arm.split("_")[1]}'])
                l=tr['live_graph']; clean=tr['clean_graph']
                assert l.shape==(500,8,6) and np.isin(l,[0,1]).all()
                degrees=np.zeros(a.shape,dtype=np.int32)
                for k,(i,j) in enumerate(pairs):
                    degrees[:,:,i]+=l[:,:,k]; degrees[:,:,j]+=l[:,:,k]
                c['eligible_pairs']+=l.size; c['edges']+=int(l.sum()); c['steps_any_edge']+=int(l.any(2).sum())
                c['receivers']+=a.size;c['nonempty_receivers']+=int((degrees>0).sum())
                c['nonzero_aggregates']+=int(tr['nonzero_group'].sum())
                c['same_state_action_changes']+=int((tr['action_live']!=tr['action_masked']).sum())
                c['live_shuffle_action_changes']+=int((tr['action_live']!=tr['action_shuffled']).sum())
                c['graph_overlap']+=int((l & clean).sum()); c['graph_union']+=int((l|clean).sum())
                c['degree_three']+=int((degrees==3).sum())
                c['eligible_to_change_shuffle']+=int(((degrees>0)&(degrees<3)).sum())
            # Replay a complete 500-step scenario per seed and arm plus every positive-delivery scenario.
            for j in sorted({0,*np.flatnonzero(ds.sum(0)>0).tolist()}):
                env = make_rware_env(cfg); env.reset(seed=int(ids[j]))
                for t in range(500):
                    raw = env.unwrapped
                    q1 = tuple(s.id for s in raw.request_queue)
                    _,rewards,done,cut,_=env.step(tuple(map(int,a[t,j])))
                    q2=tuple(s.id for s in raw.request_queue)
                    assert sum(i!=k for i,k in zip(q1,q2))==int(ds[t,j])
                    assert all(r==ds[t,j] for r in rewards) and bool(done or cut)==(t==499)
                env.close()
                replays.append((seed,arm,int(ids[j]),int(ds[:,j].sum())))
    for arm in ['private_masked','private_shuffled','clean_masked']:
        for l,r in zip(accumulated['private_live'],accumulated[arm]):
            assert np.array_equal(l,r)
    assert not all_ids.intersection(starts)
    all_ids.update(starts); unique_initials.update(starts.values())
    assert len(starts)==8
for arm,c in counts.items():
    for key,n in c.items():
        if key in summary[arm]:
            assert int(summary[arm][key])==n,(arm,key,n)
# All 8 masks x 4 receivers x 2 shifts with distinct tagged sender values.
for receiver in range(4):
    others=[j for j in range(4) if j!=receiver]
    payload=torch.arange(4,dtype=torch.float32).view(1,4,1)
    for flags in itertools.product((0,1),repeat=3):
        mask=torch.zeros(1,4,4,dtype=torch.bool)
        mask[0,receiver,others]=torch.tensor(flags,dtype=torch.bool)
        for d in [1,2]:
            donors=[others[(i+d)%3] for i,bit in enumerate(flags) if bit]
            assert all(j!=receiver for j in donors)
            expected=np.mean(donors) if donors else 0.0
            actual=shuffled_group(payload,mask,torch.full((1,4),d))[0,receiver,0].item()
            assert math.isclose(actual,expected,rel_tol=1e-6)

lines=[
  'Independent trace and provenance audit of RSS E1 CPU pilot',
  f'Verified all original ZIP .py/config bytes, three finite checkpoint states, SHA-256 identities for source scripts/configs, 32 PPO updates and 32768 environment steps per seed. Deliveries in the 64 completed stochastic-training episodes per seed: {train_summary}. These counts exclude incomplete training episodes.',
  f'Verified all 21 trace files, {len(all_ids)} distinct evaluation episode IDs, {len(unique_initials)} distinct initial-state hashes and initial-state matches across all seven arms. Each trajectory has 500 steps with four per-agent actions. Six pair columns encode unordered distinct agents.',
  f'Replayed {len(replays)} saved action sequences for 500 steps each in installed RWARE 2.0.0, including both positive delivery episodes. Every queue change, global reward, terminal step and per-step delivery agreed with the files. These are replay checks, not extra study episodes.',
  'The clean-live, private-live, random raw trace counts and control-specific totals are given below. Shuffled-group checks passed for all 64 receiver/mask/shift cases. Control reassigns other-robot content within the same timestep while preserving the receiver mask. Empty or full neighborhoods are invariant in exact arithmetic. Only partial neighborhoods can distinguish identity. Nonzero-group and edge counts for masked controls describe the computed pre-intervention channel.',
  'Private-live, private-masked, private-shuffled and clean-masked actions/delivery arrays match exactly for every stored episode. An absence of sample edges cannot empirically establish the approximately 1e-8 analytical upper bound. Seed deployment randomness is a reproducibility mechanism. The epsilon=20 statement is an ideal-Gaussian fixed-other-input sender transcript bound.',
  'Current behavioral result is inconclusive. Eight episodes per seed and three independent trained policies delivered zero under deterministic evaluation. Identical zero differences leave uncertainty unresolved and do not prove population equivalence. Five higher-level comparison tests have no confirmatory family-wise guarantee.',
  'Full profile has not been GPU-trained or validated on this machine. Its configured nominal 2,000,000 steps round up to 2,002,944 for 489 full PPO updates of 4,096; the evaluator checks realized steps. It trains on CUDA and explicitly evaluates frozen checkpoints on CPU. Require full-budget clean competence, availability of a matched no-message or clean reference, and fresh independent statistical analysis before a behavioral or allocator claim. Native forward timing is batched model compute during CPU co-execution.',
]
for arm in protocol['arms']:
    lines.append(arm+' '+json.dumps(dict(counts[arm]),sort_keys=True))
lines.append('Replay inventory '+json.dumps(replays))
out=evidence/'independent_audit.txt'
assert not out.exists()
out.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines[:5]))
