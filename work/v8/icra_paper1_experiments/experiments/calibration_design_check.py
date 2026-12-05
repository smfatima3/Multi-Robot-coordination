from pathlib import Path
import yaml,math,json
ROOT=Path(__file__).resolve().parents[1]
a=yaml.safe_load((ROOT/'configs/phase_a.yaml').read_text());b=yaml.safe_load((ROOT/'configs/base.yaml').read_text());p=yaml.safe_load((ROOT/'configs/phase_b.yaml').read_text())
L=math.log(1/b['privacy']['delta']);W=b['privacy']['window_releases'];grid=sorted(a['single_layer']['diagnostic_rho_per_release_values'])
step=a['allocation_surface']['simplex_step'];m=a['allocation_surface']['minimum_fraction']
shares=[m+j*step for j in range(round((1-3*m)/step)+1)]+[1/3]
required=sorted({(e/(math.sqrt(L+e)+math.sqrt(L)))**2/W*s for e in p['epsilon_window_values'] for s in shares})
passed=all(any(math.isclose(v,g,rel_tol=1e-10,abs_tol=0) for g in grid) for v in required)
if set(a['calibration_validation']['fit_seeds']) & set(a['calibration_validation']['validation_seeds']):passed=False
passed = passed and W == b['environment']['max_steps'] == 500 and all(c == 1.0 for c in b['model']['message_clip_norms'].values())
fitgrid=a['calibration_validation']['fit_rho_values'];heldgrid=a['calibration_validation']['heldout_rho_values']
passed = passed and not(set(fitgrid)&set(heldgrid)) and set(fitgrid)|set(heldgrid)==set(grid) and min(fitgrid)==min(grid) and max(fitgrid)==max(grid)
out={'privacy_horizon_releases':W,'claim_scope':b['privacy']['claim_scope'],'collection_design_passed':passed,'empirical_validation':'PENDING_DATA','rho_min':min(grid),'rho_max':max(grid),'layer_noise_ranges':{k:[2*c/math.sqrt(2*max(grid)),2*c/math.sqrt(2*min(grid))] for k,c in b['model']['message_clip_norms'].items()}}
p=ROOT/'results/audit/calibration_design.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if not passed:raise SystemExit('NO-GO: collection grid does not cover configured operating allocations')
