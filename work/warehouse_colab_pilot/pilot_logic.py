"""Appended to the previously validated native RWARE controller when constructing the notebook."""
import io
import zipfile


class Dispatch:
    def __init__(self,training):
        self.training=training
        self.counts=np.zeros((5,4,2),dtype=np.int64)
        self.choices=0
        self.changed=0
        self.competitive=0
        self.truth=None

    def reset_metrics(self):
        self.choices=self.changed=self.competitive=0

    def choose(self,robot,candidates,pos,t):
        ranking=[]
        for p in candidates:
            distance=manhattan(pos,p)
            age=t-robot.known[p]
            ai=sum(age>v for v in (0,4,12,24))
            di=sum(distance>v for v in (2,5,10))
            counts=self.counts[ai,di]
            if self.training:
                counts[int(p in self.truth)]+=1
            prob=(counts[1]+1)/(int(counts.sum())+2)
            ranking.append((-prob/(1+distance),p,prob))
        nearest=min(candidates,key=lambda p:(manhattan(pos,p),p))
        if self.training:
            return nearest
        _,p,prob=min(ranking)
        chosen=p if prob>=0.5 else None
        self.choices+=1
        self.competitive+=int(len(candidates)>1)
        self.changed+=int(chosen!=nearest)
        return chosen


class ScoredQueue(list):
    """Observe native replacements; two goals can replace the same queue slot in one step."""
    def __init__(self, original):
        super().__init__(original)
        self.replacements=[]

    def __setitem__(self, index, value):
        previous=self[index]
        super().__setitem__(index,value)
        self.replacements.append((index,previous.id,value.id))


def run_episode(seed,arm,dispatch):
    env=gym.make("rware-small-4ag-v2",disable_env_checker=True,observation_type=ObservationType.DICT,
                 reward_type=RewardType.GLOBAL,sensor_range=2,request_queue_size=4,max_steps=500,
                 max_inactivity_steps=500,normalised_coordinates=False,msg_bits=0)
    try:
        obs,_=env.reset(seed=seed)
        raw=env.unwrapped
        raw.request_queue=ScoredQueue(raw.request_queue)
        layout=Layout(raw.highways.copy(),raw.goals)
        robots=[Robot(i,layout) for i in range(4)]
        for robot in robots:
            robot.dispatch=dispatch
        def queue():
            return [shelf.id for shelf in raw.request_queue]
        initial=sha(json.dumps([raw.grid.tolist(),queue(),[int(a.dir.value) for a in raw.agents]]).encode())
        rack_index={pos:i for i,pos in enumerate(layout.racks)}
        blank=len(layout.racks)
        alphabet=blank+1
        p_true=np.exp(4)/(np.exp(4)+alphabet-1)
        rng=np.random.default_rng(seed+411)
        while True:
            derangement=rng.permutation(blank)
            if np.all(derangement!=np.arange(blank)):
                break
        rr_rng=np.random.default_rng(seed+221119)
        steps=500
        actions=np.zeros((steps,4),np.uint8)
        events=np.zeros(steps,np.uint8)
        reports=np.zeros(steps,np.uint16)
        dispatch.reset_metrics()
        transmissions=0
        double_updates=0
        for t in range(steps):
            patches=[read_patch(o,layout) for o in obs]
            sent=[set(p for p,requested in view.items() if requested) for view,_ in patches]
            if dispatch.training:
                occupied_by_load={(a.x,a.y) for a in raw.agents if a.carrying_shelf is not None}
                dispatch.truth={(s.x,s.y) for s in raw.request_queue if (s.x,s.y) not in occupied_by_load}
            else:
                assert dispatch.truth is None
            if arm=="dense_scrambled":
                sent=[{layout.racks[derangement[rack_index[p]]] for p in points} for points in sent]
            elif arm in ("sparse_clean","sparse_private"):
                if t%100==0:
                    for i,points in enumerate(sent):
                        symbol=min((rack_index[p] for p in points),default=blank)
                        if arm=="sparse_private" and rr_rng.random()>=p_true:
                            other=int(rr_rng.integers(alphabet-1))
                            symbol=other+(other>=symbol)
                        sent[i]={layout.racks[symbol]} if symbol!=blank else set()
                        transmissions+=1
                else:
                    sent=[set() for _ in robots]
            elif arm in ("masked","unrestricted_local"):
                sent=[set() for _ in robots]
            elif arm!="dense_clean":
                raise ValueError(arm)
            for i,robot in enumerate(robots):
                peers=set().union(*(sent[j] for j in range(4) if j!=i))
                view,occupied=patches[i]
                reports[t]+=len(peers-set(view))
                actions[t,i]=robot.decide(obs[i],view,occupied,peers,arm,t)
            before=queue()
            raw.request_queue.replacements.clear()
            obs,rewards,term,trunc,_=env.step(tuple(map(int,actions[t])))
            changes=raw.request_queue.replacements
            changed=len(changes)
            for slot,old,new in changes:
                assert before[slot]==old and new not in before
                before[slot]=new
            assert before==queue() and all(r==changed for r in rewards), (seed,arm,t,changes,rewards)
            assert bool(term or trunc)==(t==499), (seed,arm,t,term,trunc)
            double_updates+=changed-len({item[0] for item in changes})
            events[t]=changed
        if arm.startswith("sparse_"):
            assert transmissions==20
        return dict(seed=seed,arm=arm,initial=initial,deliveries=int(events.sum()),
                    same_slot_repeat_replacements=double_updates,
                    outside_reports=int(reports.sum()),dispatches=dispatch.choices,
                    competing_targets=dispatch.competitive,changed_vs_teacher=dispatch.changed,
                    actions_sha256=sha(actions.tobytes()),events_sha256=sha(events.tobytes()),
                    categorical_alphabet=alphabet,private_truth_probability=float(p_true)),actions,events
    finally:
        env.close()


def pilot(out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Run output directory must be empty")
    teacher=Dispatch(True)
    development=[]
    for seed in PROTOCOL["development_seeds"]:
        row,_,_=run_episode(seed,"dense_clean",teacher)
        development.append(row)
    learner=Dispatch(False)
    learner.counts[:]=teacher.counts
    assert learner.counts.sum()>100
    seeds=list(range(PROTOCOL["test_seed_first"],PROTOCOL["test_seed_first"]+PROTOCOL["test_seed_count"]))
    assert set(seeds).isdisjoint(PROTOCOL["development_seeds"])
    arms=PROTOCOL["arms"]
    print("Fitted dispatch on",int(learner.counts.sum()),"candidate observations.",flush=True)
    rows=[]
    traces={}
    for n,seed in enumerate(seeds,1):
        case=[]
        for arm in arms:
            row,actions,events=run_episode(seed,arm,learner)
            rows.append(row)
            case.append(row)
            traces[f"{seed}_{arm}_a"]=actions
            traces[f"{seed}_{arm}_e"]=events
        assert len({r["initial"] for r in case})==1
        if n%4==0:
            print("Evaluated",n,"of",len(seeds),"paired scenarios.",flush=True)
    def save_csv(name,records):
        with (out/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    save_csv("heldout.csv",rows)
    save_csv("development.csv",development)
    np.savez_compressed(out/"traces.npz",**traces)
    with np.load(out/"traces.npz",allow_pickle=False) as saved:
        for row in rows:
            prefix=f"{row['seed']}_{row['arm']}_"
            assert sha(saved[prefix+"a"].tobytes())==row["actions_sha256"]
            assert int(saved[prefix+"e"].sum())==row["deliveries"] and sha(saved[prefix+"e"].tobytes())==row["events_sha256"]
    rmap={(r["seed"],r["arm"]):r for r in rows}
    deliveries={a:np.array([rmap[s,a]["deliveries"] for s in seeds]) for a in arms}
    stats={a:dict(total=int(v.sum()),mean=float(v.mean()),positive=int(np.count_nonzero(v)),
                  changed_dispatches=sum(rmap[s,a]["changed_vs_teacher"] for s in seeds)) for a,v in deliveries.items()}
    comparisons=[("dense_clean","masked"),("dense_clean","dense_scrambled"),("sparse_private","masked"),
                 ("sparse_private","sparse_clean"),("dense_clean","unrestricted_local")]
    resample=np.random.default_rng(195991).integers(len(seeds),size=(20000,len(seeds)))
    effects={}
    for left,right in comparisons:
        d=deliveries[left]-deliveries[right]
        effects[left+" minus "+right]=dict(mean=float(d.mean()),ci=np.quantile(d[resample].mean(1),[.025,.975]).tolist(),
                                          differences=d.tolist())
    payload=dict(protocol=PROTOCOL,training_counts=learner.counts.tolist(),scenarios=len(seeds),arms=stats,
                 effects=effects,versions={p:version(p) for p in ("rware","gymnasium","networkx","numpy")},
                 crc_note="npz CRC, raw action hashes and event hashes validated",
                 radio_alphabet=rows[0]["categorical_alphabet"],private_truth_probability=rows[0]["private_truth_probability"])
    (out/"results.json").write_text(json.dumps(payload,indent=2))
    digest=sha(json.dumps([(r["seed"],r["arm"],r["actions_sha256"],r["events_sha256"]) for r in rows]).encode())
    (out/"receipt.txt").write_text(digest+"\n")
    archive=out.parent/(out.name+"_evidence.zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for file in sorted(out.iterdir()):
            z.write(file,file.name)
    print("RSS_PILOT_RESULT "+json.dumps(dict(episodes=len(rows),totals={a:v["total"] for a,v in stats.items()},
          effects={k:[v["mean"],*v["ci"]] for k,v in effects.items()},digest=digest)),flush=True)
    return archive
