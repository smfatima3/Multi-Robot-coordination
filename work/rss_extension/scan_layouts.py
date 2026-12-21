"""Inspect selected Lay2Graph-MAPD inputs in memory. This does not run a planner."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

PIN='f04d860374ab636ddd6199c5643e3b78b5f5505b'
ROOT=f'https://raw.githubusercontent.com/juknierim/Lay2Graph-MAPD-Framework/{PIN}/ScenarioEvaluationServices/scenario_evaluation/evaluation_mapd/'

def check(suffix,code,seed):
    layout='Warehouse_35x21'+suffix
    name='warehouse_35x21'+code
    digests={}
    def read(p):
        with urlopen(ROOT+layout+'/'+p,timeout=40) as f:
            raw=f.read()
        digests[p]=sha256(raw).hexdigest()
        return json.loads(raw)
    graph=read(f'lif_files/LIF_{name}_dist_0.5_grid.json')['layouts'][0]
    starts=read(f'system_state_files/system_state_file_{name}_grid_0.5_20_amr.json')
    orders=read(f'order_files/orders_scenario_{name}_grid_0.5_200_seed_{seed}_fq_1.json')
    nodes={x['nodeId'] for x in graph['nodes']}
    assert len(starts)==20 and len(orders)==200 and len(nodes)==len(graph['nodes'])
    assert all(o['sourceId'] in nodes and o['sinkId'] in nodes for o in orders)
    slack=[(datetime.fromisoformat(o['dueTime'])-datetime.fromisoformat(o['publishTime'])).total_seconds() for o in orders]
    return dict(layout=layout,nodes=len(nodes),orders=len(orders),robots=len(starts),
                starts_on_graph=sum(s['last_node_id'] in nodes for s in starts),
                unique_release_times=len({o['publishTime'] for o in orders}),
                slack_seconds=sorted(set(slack)),files=digests)

if __name__=='__main__':
    out=dict(commit=PIN,base=ROOT,cases=[check('','',1),check('_with_bottlenecks','_own1',11)])
    print(json.dumps(out,indent=2))
    Path(__file__).with_suffix('.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
