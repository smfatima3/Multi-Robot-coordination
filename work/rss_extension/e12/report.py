"""Generate the E12 tables, with one row per arm and no outcome exclusions."""
from pathlib import Path
import json
HOME=Path(__file__).resolve().parent
def fmt(x,d=2):
    return f'{x[0]:+.{d}f} [{x[1]:+.{d}f}, {x[2]:+.{d}f}]'
def main():
    r=json.loads((HOME/'results.json').read_bytes())
    a=json.loads((HOME/'audit.json').read_bytes())
    assert r['archive_sha256']==a['archive_sha256']
    c=r['criteria']
    rows=['# E12 · Station service after route-based observations','',
        'The four comparisons use 224 held-out starts and 4,480 offered orders per policy, all due by 270 s. Each start has 20 carriers and four picking stations. There are 1,792 paired policy evaluations. Reusing identical first-choice vectors within starts required '+str(r['distinct_shifts'])+' distinct scored shifts. Development, warm-ups and reproducibility checks are separate.','',
        'The effect is private route matching minus masked access. Layouts have equal weight. Every bracketed interval in the first table is simultaneous within the four-test family. A point is one percentage point.','',
        '| Test | Estimate [95% interval] | Requirement | Met |','|---|---:|---|:---:|']
    for k,label,test in [('peer','Peer opportunity without local read','Lower bound above +2 points'),('local','Local read available','Inside ±2 points'),('interaction','Peer minus local','Lower bound above 0'),('volume','Volume change per carrier','Lower bound above −0.1')]:
        rows.append(f'| {label} | {fmt(r["simultaneous"][k],4 if k=="volume" else 2)} | {test} | '+('Yes' if c[k] else 'No')+' |')
    rows+=['','The support check '+('passed' if c['support'] else 'failed')+'. The combined criterion for a separate camera test '+('passed.' if r['success'] else 'was not met.'),'',
        '### Sensitivity to the comparison','',
        'The intervals in this and the layout tables are pointwise. Only the first table determines whether to proceed.','',
        '| Contrast | Difference in percentage points [95% interval] |','|---|---:|']
    for k,label in [('all','All requests, private vs masked'),('route_minus_fixed','Private matching vs fixed peer'),('route_minus_recent','Private matching vs greedy recency'),('clean_minus_masked','Clean matched report vs masked'),('no_contact','No local read or matched view, private vs masked'),('both_contact','Local read and matched view, private vs masked')]:
        value=r['pointwise'][k]
        rows.append('| '+label+' | '+(fmt(value) if value else 'Insufficient support')+' |')
    rows+=['','### How often did the report have a chance to change the first stop?','',
        '| Group | Orders | Matched views | Actual peer reads | Obsolete peer reads | Admitted nonblanks | Different first choice |','|---|---:|---:|---:|---:|---:|---:|']
    for name,s in a['all']['groups'].items():
        rows.append('| '+name+' | '+' | '.join(str(s[k]) for k in ('count','opportunity','read','peer_wrong_at_release','nonblank_admitted','changed'))+' |')
    rows+=['','The both group is a subset of local. In the none group the carrier has no read and the sender has no public opportunity. Orders can still change status through other carriers and station queues. An obsolete peer read was once correct but its item had changed location by release.','',
        '### Outcomes across policies','',
        '| Policy | Correct first choice | Arrived by cutoff | Served by cutoff | Order closed by cutoff | Served by end | Gained vs mask | Lost vs mask |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,s in a['all']['arms'].items():
        rows.append('| '+name+' | '+' | '.join(str(s[k]) for k in ('correct','arrival_by_due','timely','closed_by_due','service','gains','losses'))+' |')
    rows+=['','The primary event is item service at the station. A correct first choice is the planned location, even if congestion prevents a visit. See the [adapter and policy definitions](README.md).','']
    for m,title in [('1','10 × 6 aisles, east picking'),('2','8 × 8 aisles, west picking')]:
        z=r['layouts'][m]
        rows+=['### '+title,'','| Group | Starts | Orders | Timely masked | Timely private | Gains | Losses | Change [95% interval] |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for name,s in z['cells'].items():
            k={'both':'both_contact','none':'no_contact'}.get(name,name)
            t=z['pointwise'][k]
            rows.append('| '+name+' | '+' | '.join(map(str,[s['starts'],s['orders'],s['on_time']['masked'],s['on_time']['route'],s['gains'],s['losses'],fmt(t) if t else 'Unavailable']))+' |')
        rows.append('')
    rows+=['### Recovery and observability','',
        '| Policy | Wrong first visits with pickup | Recovery (m) | Arrival to service (s) | Motion 25 s | 50 s | 100 s |','|---|---:|---:|---:|---:|---:|---:|']
    for k,s in a['all']['arms'].items():
        dist=s['mean_recovery_m']
        rows.append('| '+k+' | '+str(s['wrong_recovered'])+' | '+('—' if dist is None else f'{dist:.2f}')+' | '+f'{s["waiting_after_arrival_s"]:.2f}'+' | '+' | '.join(f'{v:.2f}%' for v in s['motion_pct'].values())+' |')
    rows+=['',f'The private route packet alone identified the target with {a["all"]["packet_pct"]:.2f}% accuracy. A blank receives half credit. The motion observer has the carrier ID and two candidate coordinates and uses the closest approach over 5 s samples. Motion comes later and falls outside the packet guarantee. Recovery is the average extra travel from wrong inspection to pickup for completed recoveries. Arrival-to-service time is conditional on service and excludes queueing before arrival.','',
        '[Full estimates](results.json) · [Sensor and event audit](audit.json) · [Compressed records](paired.jsonl.gz) · [External comparison](graph/README.md)']
    (HOME/'tables.md').write_bytes(('\n'.join(rows)+'\n').encode())
if __name__=='__main__':main()
