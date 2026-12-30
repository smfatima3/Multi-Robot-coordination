"""External check sample size. Uses only the earlier E12 intervention audit."""
from pathlib import Path
from statistics import NormalDist
from math import ceil
import hashlib,json

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/'e12'
def size():
    prior=(OLD/'override_audit/results.json').read_bytes()
    audit=json.loads(prior)['graph']
    assert audit['starts']==512
    prior_se=audit['effects']['P-M']['local']['se']
    target=1.10
    z=NormalDist().inv_cdf(1-.025/4)
    unrounded=(z*prior_se/target)**2*(audit['starts']/2)
    per_graph=int(ceil(unrounded/256)*256)
    assert per_graph==1280
    return dict(prior_sha256=hashlib.sha256(prior).hexdigest(),
                previous_paired_starts=audit['starts'],prior_local_se_pp=prior_se,
                critical_value=z,target_half_width_pp=target,
                raw_per_graph=unrounded,per_graph=per_graph,
                predicted_half_width_pp=z*prior_se*(audit['starts']/(2*per_graph))**.5)

if __name__=='__main__':
    item=size()
    out=HERE/'size.json'
    if out.exists():assert json.loads(out.read_bytes())==item
    else:out.write_bytes((json.dumps(item,indent=2)+'\n').encode())
    print(item)
