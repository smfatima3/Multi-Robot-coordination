"""Fixed first-wave XY observer. Reads only the sealed E10 archive."""
import json, math
import numpy as np
import run as r
from audit import load,weights,ci,fmt,test,header,publish

def guess_motion(path,locations):
    # Inputs are coordinates in cm, no task or load metadata.
    if len(locations)!=2 or any(len(xy)!=2 for xy in path+locations):
        raise ValueError("XY observer expects coordinate pairs only")
    dist=[min((x-a)**2+(y-b)**2 for x,y in path) for a,b in locations]
    if dist[0]==dist[1]:return -1
    return int(dist[1]<dist[0])

def score(guess,answer):
    return .5 if guess==-1 else float(guess==answer)

def assess(b,k):
    row=b['rows'][k]
    n=b['n']
    loc={q[0]:q[1:3] for q in b['pos']}
    paths={robot:[frame[i][1:3] for frame in row["frames"]] for i,robot in enumerate(v[0] for v in b['start'])}
    # Make all predictions before looking up the truth field.
    guesses=[]
    for j in row['jobs'][:n]:
        trail=paths[j[1]]
        options=[loc[j[3]],loc[j[4]]]
        guesses.append([guess_motion(trail[:t//5+1],options) for t in (25,50,100)]+[j[8]])
    y=[j[5] for j in row['jobs'][:n]]
    scores=np.array([[score(g,t) for g in vec] for vec,t in zip(guesses,y,strict=True)])
    ties=(np.asarray(guesses)==-1).sum(axis=0)
    return scores.mean(axis=0)*100,ties

def main():
    assert guess_motion([[0,0]],[[1,0],[-1,0]])==-1
    assert guess_motion([[0,0],[1,1]],[[10,1],[1,1]])==1
    assert score(-1,0)==score(-1,1)==.5
    blocks,sha=load()
    assert json.loads((r.HERE/'e10.json').read_bytes())['archive_sha256']==sha
    w=weights(blocks)
    averages={};data={};stats={}
    for k,_ in r.arms():
        cells=[assess(b,k) for b in blocks]
        matrix=np.stack([s for s,t in cells])
        data[k]=matrix
        averages[k]=w@matrix
        for n in r.SIZES:
            ix=[i for i,b in enumerate(blocks) if b['n']==n]
            ties=sum((cells[i][1] for i in ix))
            base=matrix[ix].mean(axis=0)
            stats.setdefault(n,{})[k]={'accuracy_pct':base.tolist(),'ties_or_blanks':ties.tolist(),'requests':n*len(ix)}
    ref='l50_p100_private'; mask='l50_masked'
    pv=averages[ref][:,2]
    mv=averages[mask][:,2]
    pk=averages[ref][:,3]
    assert np.allclose(averages[mask][:,3],50)
    assert np.allclose(averages['l80_p100_clean'][:,3],100)
    assert np.allclose(averages['l50_p100_clean'],averages['l80_p100_clean'])
    primary=[test('Motion during private operation minus chance',pv-50,4),
             test('Motion during masked operation minus chance',mv-50,4),
             test('Private motion minus private symbol',pv-pk,4),
             test('Private motion minus masked motion',pv-mv,4)]
    lines=['# E11 · What can an observer infer from the carrier path?','',
           f'{len(blocks)} matched starts and {sum(b["n"] for b in blocks):,} first-wave requests per policy from E10. The same trajectories provide these measurements. No additional simulated shifts are counted. The primary comparison uses 50% cue accuracy and full peer scan coverage.','',
           'The observer knows which carrier to watch and its two possible locations. It sees XY at 0, 5, …, 100 seconds. It selects the location with the smallest distance to any sample. It never receives pod IDs in transit, order events or cues. The packet observer guesses the transmitted location. Ties and blanks receive expected accuracy 50%. The prior is a fair binary draw.','',
           'All contrasts are percentage points of identification accuracy, equally weighting the two fleets. Uncertainty uses 20,000 paired bootstrap draws over starts within fleet size.','']+header(primary)
    lines+=['','## Accuracy by size and information condition','',
        'The final column gives the share of correct guesses using a single received symbol. Under masking every guess is a tie. All per-fleet rates are descriptive. A tie in a motion column receives half credit even if the robot eventually reaches the correct rack. Observer time starts with first-wave release.','',
        '| Robots | Arm | Requests | XY 25 s (%) | XY 50 s (%) | XY 100 s (%) | Motion ties at 100 s | Symbol (%) |',
        '|---:|---|---:|---:|---:|---:|---:|---:|']
    for n,stratum in stats.items():
        for name,entry in stratum.items():
            a,b,c,d=entry['accuracy_pct']
            lines.append(f'| {n} | {name} | {entry["requests"]} | {a:.2f} | {b:.2f} | {c:.2f} | {entry["ties_or_blanks"][2]} | {d:.2f} |')
    lines+=['','Motion is observed after a robot starts acting. The packet is available at release, so the comparison is time-dependent. This evaluates one geometric observer with accurate positions and two known candidates. The percentage is specific to the task and the observer. It cannot be converted into a differential privacy parameter or used to infer the behavior of every possible observer.']
    refstats=dict(private_motion=float(pv[0]),masked_motion=float(mv[0]),private_packet=float(pk[0]))
    publish('e11',dict(archive_sha256=sha,primary=primary,reference_pct=refstats,totals=stats,
           columns=['xy_25','xy_50','xy_100','symbol']),lines)
if __name__=='__main__':main()
