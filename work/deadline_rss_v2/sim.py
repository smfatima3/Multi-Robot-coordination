"""Continuous RWARE dispatch with a preassigned offered-order ledger and deadlines."""
from collections import deque
from copy import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


HERE = Path(__file__).resolve().parent
TRANSFER = HERE.parent / "continuous_transfer"
sys.path.insert(0, str(TRANSFER))
from episode import addressed, previous, recorded_decision
from radio import Radio, SLOTS


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def new_map():
    rows = []
    for y in range(20):
        if y in (0, 5, 11, 19):
            row = ".........."
        elif y in (1, 3, 6, 7, 12, 14, 16, 18):
            row = ".XX.XX.XX."
        else:
            row = ".XX....XX."
        if y == 0:
            row = row[:2] + "g" + row[3:]
        if y == 14:
            row = row[:-1] + "g"
        rows.append(row)
    return "\n".join(rows)


class ExternalQueue(list):
    """Keep native goal scoring; discard its proposed random replacement before observation."""
    def __init__(self):
        super().__init__()
        self.served = []

    def __setitem__(self, slot, native_random_candidate):
        self.served.append(self.pop(slot).id)


def make_jobs(seed, load, raw, layout):
    period = {"moderate": 22, "peak": 13}[load]
    releases = [0] * 4 + list(range(period, 500, period))
    ids_rng, due_rng, shelves_rng = [np.random.default_rng(s) for s in
                                     np.random.SeedSequence([seed, 415903]).spawn(3)]
    ids = ids_rng.permutation(len(releases)).tolist()
    deadlines = due_rng.choice([60, 100, 140], len(releases)).tolist()
    shelves = shelves_rng.choice(raw.shelfs, len(releases), replace=False)
    return [dict(id=key, release=t, due=t+duration, owner=layout.owners[(s.x, s.y)],
                 shelf=s.id, completion=-1) for key, t, duration, s in zip(ids, releases, deadlines, shelves)]


def distances(start, neighbors, allowed, blocked):
    visited = {start: 0}
    todo = deque([start])
    while todo:
        cell = todo.popleft()
        for nxt in neighbors[cell]:
            if nxt in allowed and nxt not in visited and nxt not in blocked:
                visited[nxt] = visited[cell] + 1
                todo.append(nxt)
    return visited


class RouteDispatch:
    """Compare full pickup-plus-delivery routes, including visible occupancy and staleness."""
    def __init__(self, layout, reference):
        self.layout = layout
        self.reference = reference
        self.competitive = self.disagreements = 0
        self.occupied = set()
        self.approach = {}
        to_goals = [distances(g, layout.neighbors, layout.roads, set()) for g in layout.goals]
        self.loaded = {p: min((d[entry] + 1 for d in to_goals for entry in layout.neighbors[p]
                              if entry in d), default=100) for p in layout.racks}

    def choose(self, robot, candidates, pos, t):
        if len(candidates) == 1:
            return candidates[0]
        self.competitive += 1
        key = (pos, tuple(sorted(self.occupied)))
        if key not in self.approach:
            self.approach[key] = distances(pos, self.layout.neighbors, self.layout.cells, self.occupied)
        travel = self.approach[key]
        target = min(candidates, key=lambda p: (travel.get(p, 100) + self.loaded[p]
                                                + .5 * (t-robot.known[p]), p))
        self.disagreements += target != self.reference.choose(robot, candidates, pos, t)
        return target


def simulate(seed, layout, load, controller, arm, model=None, override=None):
    from gates import admit
    seed = int(seed)
    assert layout in ("original", "new") and controller in ("original", "second", "congestion", "route")
    assert override is None or (override[0] in SLOTS and override[1] in range(4))
    ns, robot_type, counts = previous.frozen_components()
    gym = ns["gym"]
    env = gym.make("rware-small-4ag-v2", disable_env_checker=True,
                   observation_type=ns["ObservationType"].DICT, reward_type=ns["RewardType"].GLOBAL,
                   sensor_range=2, request_queue_size=4, max_steps=500, max_inactivity_steps=500,
                   normalised_coordinates=False, msg_bits=0, **({"layout": new_map()} if layout == "new" else {}))
    try:
        env.reset(seed=seed)
        raw = env.unwrapped
        geo = ns["Layout"](raw.highways.copy(), raw.goals)
        assert len(geo.racks) == 80 and len(geo.goals) == 2
        initial = fingerprint([previous.map_text(raw), raw.grid.tolist(), [a.dir.value for a in raw.agents]])
        jobs = make_jobs(seed, load, raw, geo)
        manifest = fingerprint(jobs)
        by_shelf = {j["shelf"]: j for j in jobs}
        public = []
        waiting = deque()
        next_job = 0
        committed = ExternalQueue()
        raw.request_queue = committed
        ref = ns["Dispatch"](False)
        ref.counts[:] = counts
        alternate = RouteDispatch(geo, ref) if controller != "original" else None
        robots = [robot_type(i, geo) for i in range(4)]
        for i, robot in enumerate(robots):
            robot.dispatch = ref if alternate is None else alternate
            if alternate is not None:
                # Public-owned storage sweep in a serpentine tour, choosing each band centre.
                own = [p for p in geo.racks if geo.owners[p] == i]
                anchors = [(x,y) for j,y in enumerate((2,7,12,17)) for x in ((2,7) if j%2==0 else (7,2))]
                robot.layout = copy(geo)
                robot.layout.waypoints = [min(own,key=lambda p:(abs(p[0]-x)+abs(p[1]-y),p)) for x,y in anchors]
        radio = Radio(geo, seed+281703)
        actions = np.zeros((500, 4), dtype=np.uint8)
        events = []
        slots = []
        obs = None
        for t in range(500):
            while next_job < len(jobs) and jobs[next_job]["release"] == t:
                j = jobs[next_job]
                waiting.append(j)
                # Public tickets reveal service sector and due time but never shelf ID.
                public.append((j["id"], j["owner"], j["due"]))
                next_job += 1
            refreshed = False
            while waiting and len(committed) < 4:
                j = waiting.popleft()
                committed.append(raw.shelfs[j["shelf"]-1])
                refreshed = True
            if refreshed or obs is None:
                obs = tuple(raw._make_obs(a) for a in raw.agents)
            patches = [ns["read_patch"](o, geo) for o in obs]
            radio.observe(patches, t)
            rows = []
            admitted_reports = [set() for _ in range(4)]
            if t in SLOTS:
                positions = [tuple(map(int,o["self"]["location"])) for o in obs]
                carrying = [bool(o["self"]["carrying_shelf"][0]) for o in obs]
                # All gating decisions use only public geometry/metadata and receiver's own memory.
                catalogs = [radio._catalog(sender, positions) for sender in range(4)]
                for i, pos in enumerate(positions):
                    visible = {k for c in catalogs for k in c if radio.owners[k] == i}
                    distance = min((abs(pos[0]-geo.racks[k][0])+abs(pos[1]-geo.racks[k][1])
                                    for k in visible), default=-1)
                    due,key = min(((due,key) for key,owner,due in public if owner==i and due>t),
                                  default=(-1,-1))
                    eligible = bool(visible and not carrying[i])
                    info = dict(known=int(bool(radio.memory[i])), slack=due-t if key>=0 else -1,
                                distance=distance, capacity=len(visible), eligible=eligible, focal=key)
                    choice = bool(eligible and admit(arm, info, model, seed, t, i))
                    if eligible and override is not None and (t,i) == tuple(override[:2]):
                        choice = bool(override[2])
                    rows.append(dict(t=t,i=i,**info,admit=choice))
                _,_,clean,private,check_catalogs = radio.slot(positions,carrying,patches,t)
                assert catalogs == check_catalogs
                reports = addressed(clean if arm=="clean" else private, radio)
                for i, row in enumerate(rows):
                    if row["admit"]:
                        admitted_reports[i] = {geo.racks[k] for k in reports[i]}
                    row["received"] = len(admitted_reports[i])
                    # Scorer-only values, attached after every admission decision.
                    row["available"] = len(reports[i])
                    row["sent_private"] = private[i]
                    row["sent_clean"] = clean[i]
                    row["catalog_size"] = 1 + len(catalogs[i])
            for i,(view,occupied) in enumerate(patches):
                if alternate is not None:
                    alternate.occupied = occupied
                if rows:
                    candidate, action = recorded_decision(robots[i],obs[i],patches[i],admitted_reports[i],t)
                    rows[i]["target"] = radio.indices.get(candidate,-1)
                else:
                    action = robots[i].decide(obs[i],view,occupied,set(),"assigned",t)
                actions[t,i] = action
            slots.extend(rows)
            before = set(s.id for s in committed)
            obs,reward,term,trunc,_ = env.step(tuple(map(int,actions[t])))
            assert bool(term or trunc) == (t==499)
            assert all(r==len(committed.served) for r in reward)
            assert before - set(committed.served) == {s.id for s in committed}
            for sid in committed.served:
                job = by_shelf[sid]
                assert job["release"]<=t and job["completion"] == -1
                # The transition starting at elapsed time t ends one action later.
                job["completion"] = t + 1
                public.remove((job["id"],job["owner"],job["due"]))
                events.append([t + 1,job["id"],sid])
            committed.served.clear()
        assert len(jobs)==len(by_shelf)==next_job and len(slots)==20
        assert len(events)==sum(j["completion"]>=0 for j in jobs)
        return dict(seed=seed,layout=layout,load=load,controller=controller,arm=arm,override=override,
                    initial=initial,workload_hash=manifest,actions_hash=hashlib.sha256(actions.tobytes()).hexdigest(),
                    actions=actions.tobytes().hex(),events=events,jobs=jobs,slots=slots,
                    competitive=alternate.competitive if alternate is not None else 0,
                    disagreements=alternate.disagreements if alternate is not None else 0)
    finally:
        env.close()
