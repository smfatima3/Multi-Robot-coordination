"""Generate every available planned empirical figure/table from complete summaries.
All uncertainty resamples independent training seeds, not episodes.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
from stats import percentile_bootstrap_mean
ROOT=Path(__file__).resolve().parents[1]

def main():
    base=yaml.safe_load((ROOT/'configs/base.yaml').read_text())
    b=yaml.safe_load((ROOT/'configs/phase_b.yaml').read_text())
    from validation import validate_phase_b
    paths={
      'single':ROOT/'results/phase_a/single_layer/summary.csv',
      'surface':ROOT/'results/phase_a/allocation_surface/summary.csv',
      'ablation':ROOT/'results/phase_a/mechanism_controls/summary.csv',
      'main':ROOT/'results/phase_b/frontier/summary.csv',
      'transfer':ROOT/'results/phase_c/generalization/summary.csv'}
    for path in paths.values():
        if not path.exists(): raise FileNotFoundError(f'Missing required results: {path}')
    data={k:pd.read_csv(v) for k,v in paths.items()}
    validate_phase_b(data['main'],b,base)
    for gate in ['phase_a','phase_b']:
        if json.loads((ROOT/f'results/{gate}/decision.json').read_text()).get('passed') is not True:
            raise RuntimeError(f'{gate} is not GO')
    # Require both earlier reporting entrypoints to have audited complete matrices.
    if not (ROOT/'results/phase_c/generalization_report.json').exists():
        raise RuntimeError('Run generalization_report.py before final figures')
    out=ROOT/'paper/generated';out.mkdir(parents=True,exist_ok=True)
    iterations=int(base['statistics']['bootstrap_iterations']);confidence=float(base['statistics']['confidence_level'])
    def summarize(df,keys,metric='throughput_mean'):
        if df.duplicated(keys+['seed']).any():raise ValueError('Duplicate seed/condition rows')
        rows=[]
        for key,part in df.groupby(keys,dropna=False):
            if not isinstance(key,tuple):key=(key,)
            values=part[metric].to_numpy(float)
            if len(values)<2 or not np.isfinite(values).all():raise ValueError('Insufficient finite independent seeds')
            lo,hi=percentile_bootstrap_mean(values,confidence,iterations,seed=2027)
            rows.append(dict(zip(keys,key),mean=float(values.mean()),ci_low=lo,ci_high=hi,n=len(values)))
        return pd.DataFrame(rows)
    specs=[('single',['layer','diagnostic_std']),('surface',['epsilon_window_target','allocation_slug']),('ablation',['control']),('main',['method','epsilon_window_target']),('transfer',['family','condition_index','method'])]
    for name,keys in specs:
        table=summarize(data[name],keys)
        table.to_csv(out/f'{name}_throughput.csv',index=False)
        table.to_latex(out/f'{name}_throughput.tex',index=False,float_format='%.5g')
        fig,ax=plt.subplots(figsize=(7,4))
        if name in ['single','main']:
            series,xcol=('layer','diagnostic_std') if name=='single' else ('method','epsilon_window_target')
            for label,sub in table.groupby(series):
                sub=sub.dropna(subset=[xcol]).sort_values(xcol)
                if sub.empty:continue
                ax.errorbar(sub[xcol],sub['mean'],yerr=np.maximum(0,np.vstack([sub['mean']-sub.ci_low,sub.ci_high-sub['mean']])),marker='o',label=label)
            if name=='main':
                clean=table[table.method=='clean']
                if len(clean):
                    row=clean.iloc[0];ax.axhline(row['mean'],ls='--',label='clean reference');ax.axhspan(row.ci_low,row.ci_high,alpha=.1)
            ax.set_xlabel(xcol);ax.legend()
        else:
            labels=table[keys].astype(str).agg(' / '.join,axis=1)
            if len(table)>24:
                # Allocation surfaces are best inspected as exact exported tables plus a scatter.
                ax.scatter(np.arange(len(table)),table['mean'],s=12)
                ax.set_xlabel('Condition index; exact mapping in companion CSV')
            else:
                ax.errorbar(np.arange(len(table)),table['mean'],yerr=np.maximum(0,np.vstack([table['mean']-table.ci_low,table.ci_high-table['mean']])),fmt='o')
                ax.set_xticks(np.arange(len(table)),labels,rotation=70,ha='right')
        ax.set_ylabel('Requested-shelf deliveries per environment step')
        fig.tight_layout();fig.savefig(out/f'{name}.pdf');fig.savefig(out/f'{name}.png',dpi=160);plt.close(fig)
    # Exact privacy/system summaries alongside throughput. Do not interpret public baselines as DP matched.
    metrics=[x for x in ['epsilon_window','epsilon_episode_cap','sender_payload_bytes_per_release','network_payload_bytes_per_release','decision_latency_ms_mean'] if x in data['main']]
    data['main'].groupby(['method','epsilon_window_target'],dropna=False)[metrics].mean().to_csv(out/'main_privacy_systems.csv')
    (out/'README.md').write_text('Tables and figures generated from complete seed-level summaries. Intervals are percentile bootstrap intervals over training seeds. Frontier/transfer points with fewer than 20 seeds remain exploratory. Separate tables contain exact allocation-surface conditions. Five recent external baseline results are still required before claiming a complete baseline study.')
    print(out)
if __name__=='__main__':main()
