"""One robot, one camera and one inference slot. All times are wall seconds."""
from dataclasses import dataclass, field, replace
from itertools import product, permutations
from math import inf
from .proof import Load, Segment, Limits, certify, common_prefix


def union(spans):
    out = []
    for a, b in sorted(spans):
        if b < a:
            raise ValueError("Reversed interval")
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def metrics(spans):
    model = union([(a,b) for a,b,k,*_ in spans if k == "model"])
    body = union([(a,b) for a,b,k,*_ in spans if k in ("move","photo")])
    overlap = sum(max(0., min(b,d)-max(a,c)) for a,b in model for c,d in body)
    return {"wait_s":sum(b-a for a,b in model)-overlap, "overlap_s":overlap,
            "physical_s":sum(b-a for a,b in body),
            "calls":sum(k == "model" for a,b,k,*_ in spans)}


@dataclass
class Clock:
    body: float = 0.
    slot: float = 0.
    spans: list = field(default_factory=list)

    def do(self, kind, name, length, after=0.):
        if length < 0:
            raise ValueError("Negative duration")
        attr = "slot" if kind == "model" else "body"
        start = max(after, getattr(self,attr))
        end = start+length
        self.spans.append((start,end,kind,name))
        setattr(self, attr, end)
        return end

    @property
    def end(self):
        return max(self.slot, self.body)


@dataclass(frozen=True)
class Trial:
    cost: float
    fail: bool = False
    spans: tuple = ()
    observed: tuple = ()
    reason: str = ""

    def visible(self):
        return list(self.observed), [(a,k,n) for a,b,k,n in sorted(self.spans)]


@dataclass(frozen=True)
class Scenario:
    remaining: float
    outcome: str
    retry: str = ""     # future recovery outcome, revealed only on receipt


@dataclass(frozen=True)
class Route:
    travel: float = 4
    tag: float = 2
    meter: float = 1
    recapture: float = 1
    reread: float = 1
    read_id: float = 1
    read_meter: float = 1
    validate: float = 0.
    horizon: float = 30
    allow_early: bool = True
    retained_tag: bool = False
    return_allowed: bool = True
    lifetime: float = inf
    remaining_sends: int = 3
    energy: float = inf
    reserve: float = 0.
    hover: float = 0.
    active: float = 1.


def itinerary(mode, scenario, route=Route()):
    """Construct the observable W/G/P continuations in appendix B, plus reuse.

    The pending A judgment is already in flight at t=0. Service counts for
    remaining quota exclude this dispatch. The mission ends at B.
    """
    if mode not in ("W","G","P","reuse"):
        raise ValueError(mode)
    q = route
    c = Clock()
    receipts = []
    def stop(reason):
        return Trial(q.horizon, True, tuple(c.spans), tuple(receipts), reason)
    gate = c.do("model","A.shell",scenario.remaining) + q.validate
    result = scenario.outcome
    receipts.append((gate,"A.shell",result))
    stored, meter, retraced = None, None, False
    if mode == "P":
        if not q.allow_early:
            return stop("early-capture-forbidden")
        stored = c.do("photo","A.id",q.tag)
    if mode == "reuse":
        if not q.retained_tag:
            return stop("no-valid-source")
        stored = 0.
    if mode != "W":
        c.do("move","A-B",q.travel)
        meter = c.do("photo","B.meter",q.meter)
    if result not in ("positive","negative","unknown","missing","conflict"):
        return stop("service")
    if mode != "W" and (result not in ("positive","negative") or
                        (result == "positive" and stored is None)):
        if not q.return_allowed:
            return stop("no-return")
        c.do("move","B-A",q.travel,gate)
        c.do("model","B.meter",q.read_meter,max(gate,meter))
        retraced = True
    if result not in ("positive","negative"):
        photo = c.do("photo","A.recheck",q.recapture,gate)
        gate = c.do("model","A.recheck",q.reread,photo)+q.validate
        result = scenario.retry
        receipts.append((gate,"A.recheck",result))
        if result not in ("positive","negative"):
            return stop("unresolved")
    if result == "positive":
        if stored is None:
            stored = c.do("photo","A.id",q.tag,gate)
        after = max(gate, stored, c.slot)
        if after-stored > q.lifetime:
            return stop("expired")
        c.do("model","A.id",q.read_id,after)
    if retraced or mode == "W":
        c.do("move","A-B",q.travel,gate)
    if meter is None:
        meter = c.do("photo","B.meter",q.meter)
    if not retraced:
        c.do("model","B.meter",q.read_meter,max(meter,gate))
    stats = metrics(c.spans)
    if stats["calls"]-1 > q.remaining_sends:
        return stop("requests")
    active = stats["physical_s"]
    if active*q.active + (c.end-active)*q.hover + q.reserve > q.energy:
        return stop("reserve")
    if c.end > q.horizon:
        return stop("window")
    return Trial(c.end,False,tuple(c.spans),tuple(receipts))


def route_options(bounds=(5.,10.), route=Route(), allow_defer=True, enable_early=True):
    """All supported outcomes, including positive after failed first read."""
    scenarios = [Scenario(t,x,r) for t in bounds for x,r in (
        ("negative",""),("positive",""),("unknown","positive"),("unknown","negative"))]
    result = {}
    for name in ("W","G","P","reuse"):
        if (name == "G" and not allow_defer) or (name == "P" and not enable_early):
            continue
        trials = [itinerary(name,x,route) for x in scenarios]
        result[name] = {"admitted":not any(t.fail for t in trials) and common_prefix([t.visible() for t in trials]),
                        "max_s":max(t.cost for t in trials),
                        "reasons":sorted(set(t.reason for t in trials if t.fail))}
    return result


@dataclass(frozen=True)
class Camera:
    jobs: int = 2
    ready: float = 2
    reveal: float = 6
    setup: float = 0.
    exposure: float = 4
    read: float = 4
    home: float = 2
    deadline: float = 16
    early: tuple = (0,1)
    exclusive: bool = False
    max_sends: int = 2
    max_energy: float = inf
    hold: float = 0.
    reserve: float = 0.
    expires: float = inf
    repair: float = 0.
    uncertain: bool = False
    max_early: int = 2


def possibilities(spec):
    outcomes = ("N","Y","?Y","?N") if spec.uncertain else ("N","Y")
    return tuple(x for x in product(outcomes,repeat=spec.jobs)
                 if not spec.exclusive or sum(v.endswith("Y") for v in x)<=1)


def prefixes(spec):
    """Stable order. Only complete exposures whose collection is authorized."""
    yield ()
    for k in range(1,min(spec.max_early,len(spec.early))+1):
        yield from permutations(sorted(i for i in spec.early if i in range(spec.jobs)),k)


def camera_run(spec, pre, actual):
    """Resource-calendar witness, no reading before *actual* release."""
    s = spec
    c = Clock()
    gate = s.reveal+s.setup
    c.do("move","fixed work",s.ready)
    c.do("model","gates",s.reveal)
    pictures = {j:c.do("photo",j,s.exposure) for j in pre}
    observed = [(gate,"gates",tuple(v[0] for v in actual))]
    if any(v.startswith("?") for v in actual):
        # All still-unknown fields require their own authorized recovery input.
        for j,v in enumerate(actual):
            if v.startswith("?"):
                gate = c.do("model","recover-%s"%j,s.repair,gate)
                observed.append((gate,j,v[1]))
    # First read already held photos, then take remaining required photos.
    for j in sorted(range(s.jobs),key=lambda j:(pictures.get(j,inf),j)):
        if actual[j].endswith("Y"):
            if j not in pictures:
                pictures[j] = c.do("photo",j,s.exposure,gate)
            c.do("model",j,s.read,max(gate,pictures[j]))
    c.do("move","return",s.home,gate)
    active = sum(b-a for a,b,k,n in c.spans if k in ("move","photo"))
    ok = (len(pre) == len(set(pre)) and set(pre) <= set(s.early)
          and all(a <= pictures[n]+s.expires for a,b,k,n in c.spans if k=="model" and type(n) is int))
    return c, observed, Load(c.end,active+(c.end-active)*s.hold,metrics(c.spans)["calls"]-1,ok)


def camera_proof(s, pre, *, joint=True):
    """One segment includes overlapping camera, services and return.

    The segment starts before the common prefix and branches *inside* the
    causal program. Each allowed joint assignment is checked together.
    """
    cases = possibilities(s)
    if not joint:
        cases = [x for x in cases if sum(v!="N" for v in x)<=1]
    limits = Limits(s.deadline,s.max_energy,s.max_sends,s.reserve,s.hold)
    # The known mission profile is a set of possible tuples, not a label
    # accessible to actions. Dispatch invariance is verified separately.
    rows = {}
    paths = []
    for x in cases:
        clock, facts, load = camera_run(s,pre,x)
        paths.append((facts,[(a,k,str(n)) for a,b,k,n in clock.spans]))
        rows[(x,)] = load
    invariant = common_prefix(paths)
    seg = Segment("interleaved-suffix",("outcomes",),rows)
    proof = certify((seg,),{"outcomes":cases},{"outcomes":0.},limits,depth=0)
    if not invariant:
        proof = replace(proof,admitted=False,reason="anticipatory")
    return proof
