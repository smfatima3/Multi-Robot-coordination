from pathlib import Path
import json,math
import numpy as np
import pandas as pd
import yaml
from convex_calibration import fit_convex,predict,allocate
ROOT=Path(__file__).resolve().parents[1]
LAYERS=('global','zone','individual')

def main():
    a=yaml.safe_load((ROOT/'configs/phase_a.yaml').read_text());b=yaml.safe_load((ROOT/'configs/base.yaml').read_text());pb=yaml.safe_load((ROOT/'configs/phase_b.yaml').read_text())
    vc=a['calibration_validation'];fit=set(vc['fit_seeds']);hold=set(vc['validation_seeds'])
    if fit & hold:raise ValueError('Calibration splits overlap')
    single=pd.read_csv(ROOT/'results/phase_a/single_layer/summary.csv')
    joint=pd.read_csv(ROOT/'results/phase_a/allocation_surface/summary.csv')
    if not (single.episodes==a['single_layer']['evaluation_episodes']).all() or not (joint.episodes==a['allocation_surface']['evaluation_episodes']).all():raise ValueError('Incomplete evaluation episodes')
    clean=single[single.layer=='clean'].set_index('seed').throughput_mean
    if clean.index.duplicated().any() or set(clean.index)!=fit|hold or not np.isfinite(clean).all() or (clean<=0).any():raise ValueError('Incomplete, duplicate, invalid or zero clean references')
    if not np.isfinite(single.throughput_mean).all() or not np.isfinite(joint.throughput_mean).all():raise ValueError('Nonfinite results')
    # Check every layer/budget/seed and joint grid/seed before accepting any fit.
    for layer in LAYERS:
        q=single[single.layer==layer]
        if q.duplicated(['seed','diagnostic_rho_per_release']).any():raise ValueError('Duplicate calibration cells')
        expected=len(a['single_layer']['diagnostic_rho_per_release_values'])*(len(fit)+len(hold))
        if len(q)!=expected:raise ValueError('Incomplete layer calibration')
        actual=sorted(q.diagnostic_rho_per_release.unique())
        expected_grid=sorted(a['single_layer']['diagnostic_rho_per_release_values'])
        if len(actual)!=len(expected_grid) or not np.allclose(actual,expected_grid,rtol=1e-10,atol=0):raise ValueError('Calibration rho grid mismatch')
        for _,g in q.groupby('diagnostic_rho_per_release'):
            if set(g.seed)!=fit|hold:raise ValueError('Missing layer seeds')
    if set(joint.epsilon_window_target)!=set(a['allocation_surface']['epsilon_window_values']):raise ValueError('Joint privacy targets mismatch')
    for _,g in joint.groupby(['epsilon_window_target','allocation_slug']):
        if len(g)!=len(fit|hold) or set(g.seed)!=fit|hold:raise ValueError('Missing or duplicate joint seeds')
    expected_allocations=0;step=a['allocation_surface']['simplex_step'];u=round(1/step);m=round(a['allocation_surface']['minimum_fraction']/step)
    for g in range(m,u+1):
        for z in range(m,u-g+1):expected_allocations+=int(u-g-z>=m)
    if abs((1/3)/step-round((1/3)/step))>1e-8:expected_allocations+=1
    if len(joint)!=expected_allocations*len(a['allocation_surface']['epsilon_window_values'])*len(fit|hold):raise ValueError('Incomplete joint matrix')
    models={};slopes={};sens={k:2*b['model']['message_clip_norms'][k] for k in LAYERS}
    for layer in LAYERS:
        q=single[(single.layer==layer)&single.seed.isin(fit)].copy()
        q=q[q.diagnostic_rho_per_release.apply(lambda r: any(math.isclose(r,v,rel_tol=1e-10) for v in vc['fit_rho_values']))]
        q['loss']=q.seed.map(clean)-q.throughput_mean
        curve=q.groupby('diagnostic_rho_per_release').loss.mean().sort_index();x=curve.index.to_numpy();y=curve.to_numpy()
        v=sens[layer]**2/(2*x);slopes[layer]=float(v@y/(v@v))
        models[layer]=fit_convex(x,y)
    def pred(kind,layer,rho):
        return slopes[layer]*sens[layer]**2/(2*rho) if kind=='quadratic' else predict(models[layer],rho)
    # Simultaneous union-bound bootstrap upper bounds across two models and all held-out conditions.
    tests=[]
    for kind in ['quadratic','convex']:
        groups=[]
        q=single[(single.layer!='clean')&single.seed.isin(hold)]
        for (layer,rho),part in q.groupby(['layer','diagnostic_rho_per_release']):
            residual=[((clean[row.seed]-row.throughput_mean)-pred(kind,layer,rho))/clean[row.seed] for row in part.itertuples()]
            groups.append(residual)
        for _,part in joint[joint.seed.isin(hold)].groupby(['epsilon_window_target','allocation_slug']):
            residual=[]
            for row in part.to_dict('records'):
                prediction=sum(pred(kind,k,row['rho_per_release']*row['alloc_'+k]) for k in LAYERS)
                residual.append((clean[row['seed']]-row['throughput_mean']-prediction)/clean[row['seed']])
            groups.append(residual)
        rng=np.random.default_rng(vc['bootstrap_seed']);upper=[]
        alpha=(1-vc['confidence'])/(2*len(groups))
        for residual in groups:
            values=np.square(np.asarray(residual));draw=rng.choice(values,(vc['bootstrap_iterations'],len(values)),replace=True).mean(1)
            upper.append(float(np.sqrt(np.quantile(draw,1-alpha))))
        passed=max(upper)<=vc['maximum_relative_rmse'] and (kind!='quadratic' or min(slopes.values())>0)
        allocations={};certificates={}
        if passed:
            for eps in pb['epsilon_window_values']:
                L=math.log(1/b['privacy']['delta']);R=(eps/(math.sqrt(L+eps)+math.sqrt(L)))**2/b['privacy']['window_releases']
                if kind=='quadratic':
                    scores={k:sens[k]*math.sqrt(slopes[k]) for k in LAYERS};fractions={k:v/sum(scores.values()) for k,v in scores.items()}
                    if any(fractions[k] < .1-1e-10 or fractions[k] > .8+1e-10 for k in LAYERS):
                        passed=False
                        break
                    if any(R*fractions[k] < models[k]['x'][0]-1e-10 or R*fractions[k]>models[k]['x'][-1]+1e-10 for k in LAYERS):
                        passed=False
                        break
                else:fractions,certificates[str(eps)]=allocate(models,R,minimum_fraction=.1,maximum_fraction=.8)
                allocations[str(eps)]=fractions
        tests.append({'model':kind,'passed':bool(passed),'maximum_validation_rmse_upper':max(upper),'allocations':allocations,'certificates':certificates})
    selected=next((t for t in tests if t['passed']),None)
    result={'validation_scope':'held-out fixed clean-policy response; retrained-policy transfer remains unestablished','passed':selected is not None,'selected_model':selected['model'] if selected else None,'tests':tests,'privacy_horizon_releases':b['privacy']['window_releases'],'heldout_rho_values':vc['heldout_rho_values'],'slopes':slopes,'convex_models':models,'status':'GO' if selected else 'NO-GO'}
    out=ROOT/'results/phase_a/surrogate_validation.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2))
    if selected is None:raise SystemExit('NO-GO: neither model validates on held-out single and joint perturbations')
    dest=ROOT/'generated_configs';dest.mkdir(exist_ok=True);index={}
    for eps,allocation in selected['allocations'].items():
        path=dest/f'method_derived_eps_{eps}.yaml';doc={'method':{'name':'derived','surrogate':selected['model']},'privacy':{'enabled':True,'allocation_mode':'derived','allocation_fractions':allocation}}
        path.write_text(yaml.safe_dump(doc));index[eps]={'config':str(path.relative_to(ROOT))}
        if float(eps)==float(pb['critical_epsilon_window']):(dest/'method_derived.yaml').write_text(yaml.safe_dump(doc))
    (dest/'derived_index.json').write_text(json.dumps(index,indent=2))
    print(out)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        p=ROOT/'results/phase_a/surrogate_validation.json';p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps({'passed':False,'status':'NO-GO','reason':str(exc)},indent=2))
        raise SystemExit('NO-GO: '+str(exc))
