"""E9 broadcast schedules. All inputs are public in the conditional radio model."""

SLOTS = (0, 100, 200, 300, 400)
CAP = 2
FIXED = {"fixed": (0, 200), "late": (100, 300)}
MODES = (*FIXED, "pull", "trigger")


def choose(mode, t, catalogs, owners, positions, racks, public, used):
    """Return unique broadcasters and the number of logical pull requests.

    The caller debits one packet per selected sender, even on a blank. Public
    tickets are (opaque id, owner, deadline) for outstanding orders.
    """
    if mode not in MODES or t not in SLOTS:
        raise ValueError(f"Unknown E9 schedule or slot: {mode!r}, {t}")
    if len(used) != len(catalogs) or any(n < 0 or n > CAP for n in used):
        raise ValueError("Expected one valid packet count per sender")
    available = [s for s, count in enumerate(used) if count < CAP]
    if mode in FIXED:
        return (set(available) if t in FIXED[mode] else set()), 0

    # A public sector can have several tickets. A location is worth considering
    # if at least one ticket allows approach, pickup and one loaded move.
    slack = {}
    for _, owner, due in public:
        if t < due <= 500:
            slack[owner] = max(slack.get(owner, 0), due - t)

    triggered = set()
    best = {}
    for sender in available:
        candidates = {}
        for rack in catalogs[sender]:
            owner = owners[rack]
            x, y = positions[owner]
            rx, ry = racks[rack]
            distance = abs(x - rx) + abs(y - ry)
            if distance + 2 <= slack.get(owner, 0):
                candidates.setdefault(owner, []).append(distance)
        if candidates:
            triggered.add(sender)
        for owner, distances in candidates.items():
            rank = (-len(distances), min(distances), sender)
            if owner not in best or rank < best[owner]:
                best[owner] = rank

    if mode == "trigger":
        return triggered, 0
    return {rank[2] for rank in best.values()}, len(best)
