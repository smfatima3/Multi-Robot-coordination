"""Place no objects by hand. Route one robot on the real simulator as a positive counting control."""
import argparse
import json
import sys
from pathlib import Path

import networkx as nx
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0,str(args.root / "src"))
    from icra_privacy.env import make_rware_env, reset_env, step_env
    from rware.warehouse import Action, Direction
    cfg = yaml.safe_load((args.root / "configs/base.yaml").read_text())
    env = make_rware_env(cfg)
    seed = 880001
    reset_env(env,seed)
    raw = env.unwrapped
    height,width = raw.grid_size
    graph = nx.grid_2d_graph(width,height)
    shelves = {(s.x,s.y) for s in raw.shelfs}
    routes = []
    for i, agent in enumerate(raw.agents):
        open_floor = graph.copy()
        open_floor.remove_nodes_from((a.x,a.y) for a in raw.agents if a is not agent)
        for shelf in raw.request_queue:
            loc = (shelf.x,shelf.y)
            if loc not in open_floor:
                continue
            loaded_floor = open_floor.copy()
            loaded_floor.remove_nodes_from(shelves-{loc})
            for goal in raw.goals:
                if goal not in loaded_floor or not nx.has_path(loaded_floor,loc,goal):
                    continue
                walk = nx.shortest_path(open_floor,(agent.x,agent.y),loc)
                carry = nx.shortest_path(loaded_floor,loc,goal)
                routes.append((len(walk)+len(carry),i,walk,carry))
    _,i,walk,carry = min(routes)
    agent = raw.agents[i]
    directions = {(0,-1):Direction.UP,(0,1):Direction.DOWN,(-1,0):Direction.LEFT,(1,0):Direction.RIGHT}
    observed = []
    def step(action):
        before = [s.id for s in raw.request_queue]
        actions = [Action.NOOP.value]*raw.n_agents
        actions[i] = action.value
        _,rewards,_,_ = step_env(env,actions)
        after = [s.id for s in raw.request_queue]
        events = sum(a!=b for a,b in zip(before,after,strict=True))
        assert rewards == [float(events)]*raw.n_agents
        observed.append(dict(actions=actions,queue_before=before,queue_after=after,rewards=rewards,deliveries=events))
    def follow(path):
        for (x0,y0),(x1,y1) in zip(path,path[1:]):
            target = directions[(x1-x0,y1-y0)]
            while agent.dir != target:
                step(Action.RIGHT)
            step(Action.FORWARD)
            assert (agent.x,agent.y)==(x1,y1)
    try:
        follow(walk)
        step(Action.TOGGLE_LOAD)
        assert agent.carrying_shelf in raw.request_queue
        follow(carry)
        assert sum(row["deliveries"] for row in observed)==1
    finally:
        env.close()
    args.output.write_text(json.dumps(dict(seed=seed,scope="Privileged event-counter integration check",
                                         observed_steps=observed),indent=2))


if __name__ == "__main__":
    main()
