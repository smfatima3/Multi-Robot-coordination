"""Count logical radio costs independently of the simulator and bootstrap script."""
from pathlib import Path
import json,gzip
HERE=Path(__file__).resolve().parent

def records(folder):
    return [json.loads(x)['arms'] for x in gzip.decompress(folder.read_bytes()).splitlines()]

def compare(rows,keys,modes,label):
    table=[]
    for mode in modes:
        seq=[r[f'{mode}{k}'] for r in rows for k in keys]
        n=len(seq)
        broadcasts=sum(sum(s['sent']) for s in seq)
        queries=sum(s['queries'] for s in seq)
        exhausted=sum(v==2 for s in seq for v in s['sent'])
        permitted=sum(t[4] for s in seq for t in s['slots'])
        reads=sum(t[4] and t[5]>0 for s in seq for t in s['slots'])
        assert all(max(s['sent'])<=2 and s['packets']==sum(s['sent']) for s in seq)
        assert reads<=permitted
        table.append(f'| {label} | {mode} | {n} | {broadcasts} | {queries} | {(broadcasts+queries)/n:.2f} | {exhausted}/{4*n} | {permitted} | {reads} |')
    return table

def main():
    original=records(HERE.parents[1]/'rss_full/data/e9.jsonl.gz')
    new=records(HERE/'paired.jsonl.gz')
    assert len(new)==len(original)==64
    r=json.loads((HERE/'estimates.json').read_bytes())
    # Recompute all primary point estimates from paired integer counts.
    for label,stats in r['primary'].items():
        a,b=label.split(' - ')
        vals=[]
        for cap in (.5,1,2,4):
            x,y=a+'_'+str(cap),b+'_'+str(cap)
            pairs=[(s[x],s[y]) for s in new]
            assert all(t['due']==u['due'] for t,u in pairs)
            delta=100*sum(t['on']-u['on'] for t,u in pairs)/sum(t['due'] for t,u in pairs)
            assert abs(delta-r['by_cap'][f'{label} at {cap}'][0])<1e-9
            vals.append(delta)
        assert abs(sum(vals)/len(vals)-stats[0])<1e-9
    modes=['fixed','late','pull','trigger']
    body=['# Radio traffic and opportunities to read','',
        'E9 used a cap of 4. E9R sums four budget settings for the same 64 starts within its own cohort. The original and revised cohorts use different seeds. Compare per-shift rates. The denominator for exhaustion counts sender-shifts, including senders that never broadcast. One logical message means one query or one broadcast irrespective of recipient count.','',
        '| Study | Schedule | Shifts | Broadcasts | Queries | Messages / shift | Both releases spent | Potential admissions | Addressed nonblank reads |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    body+=compare(original,[''],modes,'E9')
    body+=compare(new,['_0.5','_1','_2','_4'],modes+['early'],'E9R')
    body+=['','A receiver can qualify in a silent slot. It can also qualify when every transmitted symbol is blank or addressed elsewhere. For this reason the original admission count is unsuitable as a measure of received messages. Here the final column counts admitted receiver-slots with one or more nonblank symbols addressed to that receiver. This clarification does not change any service outcomes.']
    (HERE/'costs.md').write_text('\n'.join(body)+'\n',encoding='utf-8')
    print('\n'.join(body[3:14]))
if __name__=='__main__':main()
