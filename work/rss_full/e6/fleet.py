"""A small, event-driven guided-aisle warehouse model for E6."""
from collections import Counter, deque
from dataclasses import dataclass
from hashlib import sha256
from heapq import heappop, heappush
import json
import math
from pathlib import Path
from random import Random


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "protocol.json").read_bytes())
T = SPEC["horizon_seconds"]
K = SPEC["kinematics"]
STATIONS = SPEC["stations"]
AISLES = SPEC["aisles"]
BLANK = -1


def travel(metres, loaded=False, turns=0):
    """Travel from rest to rest with an acceleration limit and quarter-turns."""
    speed = K["loaded_speed_m_s"] if loaded else K["empty_speed_m_s"]
    accel = K["acceleration_m_s2"]
    if metres <= speed * speed / accel:
        seconds = 2 * math.sqrt(metres / accel)
    else:
        seconds = metres / speed + speed / accel
    return seconds + turns * K["quarter_turn_seconds"]


@dataclass(frozen=True)
class Job:
    robot: int
    released: float
    due: float
    aisle: int
    service: float
    coverage_coin: float
    cue_coin: float
    wrong_cue: int
    ranking: tuple

    def cue(self, accuracy):
        return self.aisle if self.cue_coin < accuracy else self.wrong_cue


def manifest(n, period, seed):
    rng = Random(seed)
    jobs = []
    for robot in range(n):
        released = rng.uniform(0, period)
        while released < T:
            aisle = rng.randrange(AISLES)
            rank = list(range(AISLES))
            rng.shuffle(rank)
            wrong = rng.choice([a for a in rank if a != aisle])
            jobs.append(Job(robot, released, released + rng.choice(SPEC["deadline_windows_seconds"]),
                            aisle, rng.choice(SPEC["station_service_seconds"]), rng.random(),
                            rng.random(), wrong, tuple(rank)))
            released += period
    return jobs


def perturb(symbol, coin):
    """One uniform draw over four aisle codes and blank, with randomized response."""
    weight = math.exp(SPEC["epsilon_per_sender_packet"])
    x = coin * (weight + AISLES)
    if x < weight:
        return symbol
    alternatives = [a for a in range(BLANK, AISLES) if a != symbol]
    return alternatives[int(x - weight)]


class Shift:
    def __init__(self, n, jobs, seed, accuracy, coverage, arm):
        self.n = n
        self.jobs = jobs
        self.arm = arm
        self.accuracy = accuracy
        self.coverage = coverage
        self.pending = [deque() for _ in range(n)]
        self.busy = [False] * n
        self.tried = [set() for _ in jobs]
        self.seen = set()
        self.inbox = {}
        self.eligible_aisles = set(range(AISLES))
        self.free = {}
        self.stats = Counter()
        self.completed = {}
        self.events = []
        self.serial = 0
        self.radio = Random(seed + 813401)
        self.now = 0
        for j, job in enumerate(jobs):
            self.schedule(job.released, self.arrival, j)
        for time in SPEC["clock_seconds"]:
            self.schedule(time, self.broadcast)

    def schedule(self, time, callback, *args):
        assert time >= self.now
        self.serial += 1
        heappush(self.events, (time, self.serial, callback, args))

    def reserve(self, name, index, duration):
        """One exclusive block at a time. Waiting vehicles use off-lane buffers."""
        key = name, index
        start = max(self.now, self.free.get(key, 0))
        end = start + duration
        self.free[key] = end
        kind = "station" if name == "station" else "lane"
        wait = min(start, T) - self.now
        self.stats[kind + "_wait_s"] += wait
        self.stats[kind + "_waits"] += int(wait > 0)
        return start, end

    def arrival(self, j):
        robot = self.jobs[j].robot
        self.pending[robot].append(j)
        if not self.busy[robot]:
            self.launch(robot)

    def launch(self, robot):
        self.busy[robot] = True
        _, end = self.reserve("launch", robot % STATIONS, travel(K["launch_m"], turns=1))
        self.schedule(end, self.choose, self.pending[robot][0])

    def peer_for(self, sender):
        return (sender + STATIONS) % self.n

    def broadcast(self):
        # ID and ownership are public. Content comes only from a passing scanner.
        for sender in range(self.n):
            queue = self.pending[self.peer_for(sender)]
            j = queue[0] if queue else None
            truth = self.jobs[j].aisle if j in self.seen else BLANK
            symbol = perturb(truth, self.radio.random()) if self.arm == "private" else truth
            self.stats["packets"] += 1
            self.stats["observed_packets"] += int(truth != BLANK)
            if self.arm != "masked" and j is not None and symbol != BLANK:
                self.inbox[j] = symbol
                self.stats["addressed"] += 1

    def choose(self, j):
        job = self.jobs[j]
        tried = self.tried[j]
        cue = job.cue(self.accuracy)
        local = cue if cue not in tried else next(a for a in job.ranking if a not in tried)
        report = self.inbox.pop(j, BLANK)
        target = report if report != BLANK and report not in tried else local
        assert target in self.eligible_aisles and target not in tried
        self.stats["choices"] += 1
        self.stats["changed"] += int(target != local)
        self.stats["corrected"] += int(target != local and target == job.aisle)
        self.stats["spoiled"] += int(target != local and local == job.aisle)
        tried.add(target)
        _, end = self.reserve("entry", target, travel(K["entry_m"], turns=1))
        self.schedule(end, self.join_scan, j, target)

    def join_scan(self, j, aisle):
        # Only the service process uses ground truth to set the pickup delay.
        hit = aisle == self.jobs[j].aisle
        duration = K["inspection_seconds"] + (K["pickup_seconds"] if hit else 0)
        start, end = self.reserve("scanner", aisle, duration)
        self.schedule(start, self.observe_peer, self.jobs[j].robot, aisle)
        self.schedule(end, self.exit_aisle, j, aisle, hit)

    def observe_peer(self, robot, aisle):
        queue = self.pending[self.peer_for(robot)]
        if queue:
            j = queue[0]
            job = self.jobs[j]
            if job.aisle == aisle and job.coverage_coin < self.coverage:
                self.seen.add(j)

    def exit_aisle(self, j, aisle, hit):
        job = self.jobs[j]
        if hit:
            removed = self.pending[job.robot].popleft()
            assert removed == j
            self.stats["picked"] += 1
        else:
            self.stats["misses"] += 1
        _, end = self.reserve("exit", aisle, travel(K["exit_m"], loaded=hit))
        if hit:
            self.schedule(end, self.return_to_station, j)
        else:
            self.schedule(end, self.recirculate, j, aisle)

    def recirculate(self, j, aisle):
        _, end = self.reserve("recirculation", aisle, travel(K["recirculation_m"], turns=2))
        self.schedule(end, self.choose, j)

    def return_to_station(self, j):
        station = self.jobs[j].robot % STATIONS
        _, end = self.reserve("return", station, travel(K["return_m"], loaded=True, turns=1))
        self.schedule(end, self.join_station, j)

    def join_station(self, j):
        job = self.jobs[j]
        _, end = self.reserve("station", job.robot % STATIONS, job.service)
        self.schedule(end, self.serve, j)

    def serve(self, j):
        job = self.jobs[j]
        assert job.released < self.now <= T and j not in self.completed
        self.completed[j] = self.now
        self.busy[job.robot] = False
        if self.pending[job.robot]:
            self.launch(job.robot)

    def run(self):
        while self.events and self.events[0][0] <= T:
            self.now, _, callback, args = heappop(self.events)
            callback(*args)
        assert self.stats["packets"] == len(SPEC["clock_seconds"]) * self.n
        assert len(self.completed) <= self.stats["picked"] <= len(self.jobs)
        timely = {j for j, time in self.completed.items() if time <= self.jobs[j].due <= T}
        self.stats.update(on=len(timely), volume=len(self.completed))
        # Hash the full ordered sequence without storing heavy route or step logs.
        events = [(j, round(t, 9)) for j, t in self.completed.items()]
        fingerprint = sha256(json.dumps(events).encode()).hexdigest()
        return timely, self.stats, fingerprint
