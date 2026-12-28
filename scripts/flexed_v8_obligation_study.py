"""Synthetic instrument for the offline V8 evidence client. Model transport is absent."""
from argparse import ArgumentParser
from collections import defaultdict, Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean, median
from time import perf_counter
from types import SimpleNamespace

from experiments.task_attack.tasks import SCENES
from experiments.task_attack.evaluate import evaluate
from research.flexed_v8.requirements import Goal
from research.flexed_v8.experience import Price, Sample, windows, choose
from scripts.flexed_v8_language import example, world
from scripts.flexed_v8_task_span import library, serialize, FULL
from scripts.flexed_v8_obligation_loop import (Card, Flow, POSITIONS, CONDITIONS, SECOND, PROGRAMS,
                                        IDENTITY, Unfinished, check, execute, reserve)

SEED = 812763
BUDGET = .040
DEADLINE = 720
REPAIR = (4.5, 1.2)
START = 6.
SITES = ("H",)+tuple(x+str(i) for x in "SD" for i in POSITIONS)
PAGES = Path("docs/FLEXED_V8_OFFER_")


@dataclass(frozen=True)
class Flight:
    moves: dict
    photos: dict

    @property
    def bound(self):
        return dict(move=max(self.moves.values()),photo=max(self.photos.values()),check=BUDGET)


@dataclass(frozen=True)
class Service:
    block: int
    each: tuple
    group: tuple

    def __post_init__(self):
        check(len(self.each)==4 and all(0 < u < s <= 45 for s,u in self.each+(self.group,)),
              "Service clock outside bound")


@lru_cache(None)
def vehicle():
    """Shared event map. Median per observed edge. Missing edges route via public S points."""
    from scripts.flexed_v8_body_history import archive, HISTORY
    check(max(HISTORY) <= 73, "Late action")
    times = defaultdict(list)
    for v in archive():
        times[v["kind"],v["source"],v["target"]].append(v["median_s"])
    photo = {k:median(times["photo",k,k]) for k in SITES}
    moves = {(a,b):median(times["move",a,b]) for a in SITES for b in SITES if times["move",a,b]}
    # Only charge unobserved edges as combinations. Do not shorten measured direct values.
    path = dict(moves)
    for mid in SITES[1:5]:
        for a,b in product(SITES,repeat=2):
            if a != b and (a,mid) in path and (mid,b) in path:
                path[a,b] = min(path.get((a,b),float("inf")), path[a,mid]+path[mid,b])
    for a,b in product(SITES,repeat=2):
        if a != b:
            moves.setdefault((a,b),path[a,b])
    check(min(photo.values())>0 and min(moves.values())>0, "Free exposure or movement")
    return Flight(moves,photo)


@lru_cache(None)
def train_clocks():
    from scripts.flexed_v8_compression_lab import support
    clocks = []
    for key, pairs in support().blocks:
        n = FULL[int(key.split("-")[-1])]
        if n <= 73:
            for single,group in pairs:
                clocks.append(Service(n,tuple((w+r,w) for w,r in single),(sum(group),group[0])))
    check(len({s.block for s in clocks}) >= 4, "Missing timing blocks")
    return tuple(clocks)


@lru_cache(None)
def test_clocks():
    from scripts.flexed_v8_clock_probe import timings
    clocks = [Service(int(k.split("-")[1]),tuple(row),many)
              for k,(_,row,many) in sorted(timings().items()) if int(k.split("-")[1]) > 80]
    check(len(clocks)==5 and {s.block for s in clocks} == {83,85,86}, "Incorrect stress set")
    return tuple(clocks)


class Calendar:
    """Only port() is supplied to the policy. The fixture is accessed on receipt only."""
    def __init__(self, flight, service, devices, fault=None, charge=BUDGET):
        self.flight = flight
        self.service = service
        self.devices = devices
        self.now = charge
        self.position = "H"
        self.pictures = []
        self.asks = []
        self.moves = []
        self.report = None
        self.motion = self.shutter = 0.
        self.fault = fault
        self.busy = False
        self.primary = self.calls = 0
        self.charge = charge

    def port(self):
        return SimpleNamespace(begin=self.begin, go=self.go, photo=self.photo,
                               ask=self.ask, submit=self.submit)

    def begin(self):
        check(not self.calls and not self.pictures,"Duplicate start")
        self.photo("H", False)
        self.calls = 1
        self.now += START

    def go(self, view):
        if view != self.position:
            check(view in SITES, "Outside map")
            duration = self.flight.moves[self.position,view]
            self.moves.append((self.position, view, self.now, self.now+duration))
            self.position = view
            self.motion += duration
            self.now += duration

    def photo(self, view, spare):
        check(view == self.position, "Camera pose")
        elapsed = self.flight.photos[view]
        self.pictures.append((view,self.now,self.now+elapsed,spare))
        self.shutter += elapsed
        self.now += elapsed
        return len(self.pictures)-1

    def ask(self, items, phase):
        check(not self.busy and len(items) in (1,4), "Invalid service concurrency or width")
        self.calls += 1
        self.busy = True
        if phase == "primary":
            check(self.primary+len(items) <= 4, "Primary sequence exhausted")
            duration, write = self.service.group if len(items) == 4 else self.service.each[self.primary]
            self.primary += len(items)
        else:
            duration, write = REPAIR
        start = self.now
        self.now += write
        if self.fault == "loss" and self.calls == 2:
            duration = 45.
        due = start+duration
        read = False
        def get():
            nonlocal read
            check(not read and self.busy,"Duplicate release")
            read = True
            self.now = max(self.now,due)
            self.busy = False
            if self.fault == "loss" and self.calls == 2:
                self.asks.append((phase,start,start+write,due,self.now,items,()))
                raise Unfinished("lost-service")
            answer = []
            # No camera query can access values from a different station.
            for j,q in enumerate(items):
                view, _, when, _ = self.pictures[q.source]
                check(view == q.station and view != "H" and when <= start, "No photo")
                index = int(view[1])-1
                missing = j == 0 and (self.fault == "persistent" or
                    self.fault == "once" and self.calls == 2)
                values = {key:self.devices[index][key] for key in q.fields} if not missing else {}
                answer.append((q.source,values))
            self.asks.append((phase,start,start+write,due,self.now,items,tuple(answer)))
            return answer
        return SimpleNamespace(done=lambda: self.now >= due, get=get)

    def submit(self, report):
        check(self.position == "H" and not self.busy and self.report is None, "Invalid delivery")
        self.report = report


def verify(io, card, spec):
    """Separate endpoint audit. No calls to the planner's remaining-work or sensor gates."""
    if (io.now>DEADLINE or io.motion>240 or io.calls>14 or not io.report
            or io.busy or io.position != "H" or len(io.asks)+1 != io.calls):
        return False
    if not evaluate(dict(devices=io.devices,score_spec=spec),io.report)["correct"]:
        return False
    if not io.asks or not io.moves or io.moves[-1][1] != "H" or io.moves[-1][2] < io.asks[-1][4]:
        return False
    # Verify events against a fresh map of knowledge and exposure stamps.
    records = [{} for _ in POSITIONS]
    when = [{} for _ in POSITIONS]
    camera = card.mode != "shared" and card.second in spec["required"]
    target = spec.get("target")
    if not io.pictures or io.pictures[0][0] != "H":
        return False
    end = io.pictures[0][2]+START
    successful = set()
    omitted = []
    retries = 0
    for phase,a,w,b,t,probes,replies in io.asks:
        if not (end <= a < w < b <= t and b-a <= 45.000001 and len(probes)==len(replies)
                and len(probes) in (1,4) and len({q.source for q in probes}) == len(probes)):
            return False
        if (len(probes)>1 and (not card.batch or target or len({q.station for q in probes}) != 4)
                or phase not in ("primary","follow","repair")):
            return False
        if phase == "repair":
            retries += 1
            if retries>1 or len(omitted)!=1 or tuple(omitted)!=probes:
                return False
            omitted = []
        elif omitted:
            return False
        end = t
        for q,(key,row) in zip(probes,replies):
            if not (0 <= key < len(io.pictures) and q.source == key and
                    io.pictures[key][0] == q.station and io.pictures[key][2] <= a):
                return False
            if key in successful and not card.reuse:
                return False
            i = int(q.station[1])-1
            if (q.station == "H" or target and any(r.get("identity")==target for r in records)
                    and records[i].get("identity") != target):
                return False
            if not target and earlier_exclusion(spec,records,i,io.devices,card.goal.rank):
                return False
            if q.station[0]=="D" and (not camera or card.mode != "either"
                                        and when[i].get("identity",float("inf")) > a):
                return False
            if not q.fields or len(set(q.fields)) != len(q.fields):
                return False
            for name in q.fields:
                if (name in records[i] or name not in ["identity"]+spec["required"] or name=="order_count" or
                        (name == card.second and camera) != (q.station[0] == "D") or
                        target and name!="identity" and (records[i].get("identity") != target or
                        when[i].get("identity",float("inf")) > a)):
                    return False
            if set(row)-set(q.fields) or any(v!=io.devices[i][k] for k,v in row.items()):
                return False
            if len(row) != len(q.fields):
                omitted.append(q)
                continue
            successful.add(key)
            records[i].update(row)
            when[i].update({k:t for k in row})
    if omitted or not verify_body(io,card,spec,records,when,camera):
        return False
    if card.goal.rank and any(card.goal.rank[0] not in r for r in records):
        return False
    # Any delivered identity and property must have returned from the correct
    # view. User order counts are statements in the text, not visual facts.
    pairs = {r["object_id"]:r["facts"] for r in io.report["records"]}
    if len(pairs) != len(io.report["records"]):
        return False
    if set(pairs) - {r.get("identity") for r in records}:
        return False
    for actual, observed in zip(io.devices,records):
        name = actual["identity"]
        if name in pairs:
            if observed.get("identity") != name:
                return False
            for k in spec["required"]:
                if k == "order_count":
                    if dict(card.goal.orders).get(name) != pairs[name].get(k):
                        return False
                elif k not in observed or observed[k] != pairs[name].get(k):
                    return False
        elif not target and not eliminated(spec, observed, actual):
            return False
    return True


def earlier_exclusion(spec, records, i, devices, rank):
    # Do not use the ex-post minimum from the grading contract in a prefix.
    if rank:
        k, direction = rank
        if not all(k in r for r in records):
            return False
        best = (min if direction=="min" else max)(r[k] for r in records)
        return records[i][k] != best
    return eliminated(spec, records[i], devices[i])


def verify_body(io, card, spec, records, when, camera):
    """Check the physical log independently at movement *and* shutter onset."""
    ops = [(a,b,src,dst,None) for src,dst,a,b in io.moves]
    ops.extend((a,b,view,view,j) for j,(view,a,b,_) in enumerate(io.pictures))
    point, end, flight, shutter = "H", io.charge, 0., 0.
    for a,b,src,dst,frame in sorted(ops,key=lambda e:e[0]):
        if src != point or a<end or not a<b or dst not in SITES:
            return False
        if frame != 0 and a < io.pictures[0][2]+START:
            return False
        for _,t,w,d,hold,_,_ in io.asks:
            if a<w and b>t or t<=a<hold and (not card.advance or a>=d):
                return False
        if dst.startswith("D"):
            if not camera:
                return False
            i = int(dst[1])-1
            visible = [{k:v for k,v in row.items() if when[j][k]<=a} for j,row in enumerate(records)]
            if card.mode=="released":
                if "identity" not in visible[i]:
                    return False
                if spec.get("target") and visible[i]["identity"] != spec["target"]:
                    return False
                if earlier_exclusion(spec,visible,i,io.devices,card.goal.rank):
                    return False
            if card.mode=="local" and not any(s=="S"+dst[1] and t<=a for s,_,t,_ in io.pictures):
                return False
        if frame is None:
            elapsed = io.flight.moves.get((src,dst),-1.)
            flight += b-a
        else:
            elapsed = io.flight.photos[dst]
            shutter += b-a
        if abs(b-a-elapsed)>1.e-6:
            return False
        point, end = dst,b
    return (point == "H" and abs(end-io.now)<1.e-6 and abs(flight-io.motion)<1.e-6
            and abs(shutter-io.shutter)<1.e-6)


def eliminated(spec, observed, device):
    """A nonmember needs a witnessed negative, never just an omitted positive."""
    for k,v in spec.get("predicate",{}).items():
        if k in observed and observed[k] != v:
            return True
    if any(k in observed and observed[k]<=v for k,v in spec.get("greater",{}).items()):
        return True
    if any(k in observed and observed[k]>v for k,v in spec.get("less_equal",{}).items()):
        return True
    if "identity" in observed and "box_count" in observed:
        n,order = observed["box_count"],device["order_count"]
        if ("unequal" in spec and n == order or "less_than_fields" in spec and n >= order
                or "greater_than_fields" in spec and n <= order):
            return True
    return False


def run(card, plan, flight, service, devices, spec, *, fault=None, charge=BUDGET, flow=Flow()):
    io = Calendar(flight,service,devices,fault,charge)
    problem = ""
    try:
        work = execute(card,plan,io.port(),flow=flow)
    except Unfinished as exc:
        problem = str(exc)
        io.go("H")
        work = None
    passed = bool(not problem and verify(io,card,spec))
    total = io.now if passed else DEADLINE
    wait = io.now-io.motion-io.shutter-charge
    if not problem and not passed:
        problem = "audit"
    used = len(work.reserved & work.used) if work else 0
    return dict(passed=int(passed),seconds=total,wait=wait,actual=io.now,requests=io.calls,move=io.motion,
                photos=len(io.pictures),prepared=len(work.reserved) if work else sum(int(x[3]) for x in io.pictures),
                adopted=used, reused=work.reused if work else 0,repair=sum(r[0]=="repair" for r in io.asks),
                envelopes=io.calls<=14 and io.motion<=240 and io.now<=720,
                failure=problem)

def calibration(scene, seed):
    """Disjoint synthetic training records. Never export fixture answers to a decision."""
    r = Random(SEED + 50000 + seed)
    rows = world(scene,0)
    for row in rows:
        row.update(temperature=r.choice((45,65,70,71,81,85)), box_count=r.randint(1,5),
                   color=r.choice(("red","blue","white")), cracked=bool(r.randrange(2)),
                   blocked=bool(r.randrange(2)), extinguisher_present=bool(r.randrange(2)),
                   vehicle_present=bool(r.randrange(2)),restricted=bool(r.randrange(2)))
    r.shuffle(rows)
    return rows


def calibration_price(card, plan, flight, clock, material, *, flow=Flow()):
    # No calculator feedback or real-episode grades. Use the simulated historical
    # camera receipts and actual incurred cost of this complete program only.
    io = Calendar(flight,clock,material)
    task = execute(card,plan,io.port(), flow=flow)
    check(io.report and not task.pending().open and io.position == "H"
          and io.calls<=14 and io.motion<=240 and io.now<=DEADLINE,"Unfinished calibration")
    return io.now


def prices(card, scene, flight, clocks, arms):
    """One paired block per historical timing origin. Four calibration episodes per block."""
    rows = []
    for c in clocks:
        outcomes = []
        for n in range(4):
            material = calibration(scene,c.block*4+n)
            outcomes.append({m:calibration_price(card,m,flight,c,material) for m in arms})
        by_action = {m:mean(v[m] for v in outcomes) for m in arms}
        rows.append(Sample(str(c.block),str(c.block),max(by_action.values()),(by_action,)))
    check(len({r.block for r in rows}) == len(rows),"Service origin multiplicity")
    groups = windows(rows,n=16,minimum=4)
    if groups:
        for m in arms:
            groups["slow-"+m] = sorted(rows,key=lambda v:-v.outcome[0][m])[:(len(rows)+3)//4]
    return groups


def select(card, bound, groups, default="G", *, risk=None, motion=240, requests=14):
    """Bound each option on the same public resources. Fall back instead of assuming a grant."""
    allowed = []
    for m in card.dispatchable():
        proof = reserve(card,m,bound,motion=motion,requests=requests)
        if proof is not None and proof.admitted:
            allowed.append(m)
    if default not in allowed:
        return dict(selected=None,why="return-to-controller",scores={})
    def amount(m, sample):
        v = sample.outcome[0][m]
        worst = (risk or {}).get(m,0.)
        return Price(v,v+(DEADLINE-v)*worst,0.,worst)
    return choose(default,allowed,groups,amount,margin=.25,max_risk=0.,overhead=BUDGET)


def fixtures(source):
    """Evaluation order is permuted separately, without changing the user instruction."""
    for i in range(48):
        text, devices, spec = example(source.label,i)
        check(text == source.sentence,"Evaluation question changed")
        Random(SEED+90000+i).shuffle(devices)
        yield i,devices,spec


ROUTES = ("W","G","early","collect","other","experience","from_wait")
METRICS = ("passed","seconds","wait","requests","move","photos","prepared","adopted","reused")
VERSIONS = ("clean","once","persistent","loss")


def decide(source, mode, flight, clocks):
    card = Card(Goal.parse(source.offer, source.sentence),SECOND[SCENES[source.label]],mode)
    arms = card.dispatchable()
    start = perf_counter()
    groups = prices(card,SCENES[source.label],flight,clocks,arms)
    built = perf_counter()
    origin = select(card,flight.bound,groups)
    end = perf_counter()
    alternative = select(card,flight.bound,groups,"W")
    fees = 1000*(end-built)
    check(origin["selected"] and alternative["selected"], "Control resources too small")
    # Budget misses are kept. Never throw away a slow call or replace it by the best run.
    if fees > 1000*BUDGET:
        origin = dict(selected="G",why="compute-timeout",scores={})
    route = dict(W="W",G="G",early="P" if "P" in arms else "G",
                 collect="batch" if "batch" in arms else "G",
                 experience=origin["selected"],from_wait=alternative["selected"])
    route["other"] = "reverse" if "reverse" in arms else route["collect"]
    locked = select(card,flight.bound,groups,risk={m:.001 for m in arms if m!="G"})
    check(locked["selected"]=="G","Unresolved additional risk")
    checks = {m:reserve(card,m,flight.bound) for m in arms}
    check(all(v.admitted for v in checks.values()), "A fixed control lacks a certificate")
    return card,route,dict(availability=".".join(arms),choice=origin["selected"],alternate=alternative["selected"],
                 why=origin["why"],fee_ms=fees,build_ms=1000*(built-start),
                 risk_preserved=int(locked["selected"]=="G"),
                 max_reserve_s=max(v.bound for v in checks.values()))


def weighted(rows):
    """Average within origin before averaging timing origins. Failure rows stay in every average."""
    by = defaultdict(list)
    for block,v in rows:
        by[block].append(v)
    check(set(by)=={83,85,86} and len(rows)==240 and all(len(v) in (48,96) for v in by.values()),
          "Incomplete task or clock")
    return {k:mean(mean(v[k] for v in vals) for vals in by.values()) for k in METRICS}


def cell(source, condition, flight, train, test):
    scene = SCENES[source.label]
    label = dict(scene=scene, family=source.label, condition=condition)
    if source.offer is None:
        missing = dict.fromkeys(METRICS,0.)
        missing["seconds"] = DEADLINE
        return ([dict(label,rule=k,plan="unsupported",executed=0,fail=0,**missing)
                 for k in ROUTES],None,[])
    card, rules, decision = decide(source,condition,flight,train)
    policies = card.dispatchable()
    by = defaultdict(list)
    counts = Counter()
    faults = []
    worst = 0.
    for i,devices,spec in fixtures(source):
        for clock in test:
            for m in policies:
                start = perf_counter()
                v = run(card,m,flight,clock,devices,spec)
                dt = 1000*(perf_counter()-start)
                worst = max(worst,dt)
                counts["clock_excess"] += int(dt>1000*BUDGET)
                counts["envelope_fail"] += int(not v["envelopes"])
                counts["paths"] += 1
                counts["failed"] += int(not v["passed"])
                by[m].append((clock.block,v))
        # One ordinary clock and every returned program on every field fixture.
        for fault in VERSIONS[1:]:
            for m in policies:
                v = run(card,m,flight,test[0],devices,spec,fault=fault)
                counts[fault+"_attempts"] += 1
                counts[fault+"_passed"] += v["passed"]
                counts[fault+"_budget"] += int(not v["envelopes"])
    results = []
    for k in ROUTES:
        plan = rules[k]
        totals = weighted(by[plan])
        results.append(dict(label,rule=k,plan=plan,executed=len(by[plan]),
                       fail=sum(1-v["passed"] for _,v in by[plan]),**totals))
    faults.append(dict(label,**{k:counts[k] for k in ("paths","failed","envelope_fail")+
                    tuple(f+"_"+s for f in VERSIONS[1:] for s in ("attempts","passed","budget"))}))
    return results,dict(label,**decision,max_event_ms=worst,clock_excess=counts["clock_excess"]),faults


def summaries(cells):
    for tag in ("supported","all","equipment","campus","warehouse",*CONDITIONS):
        for name in ROUTES:
            sub = [v for v in cells if v["rule"]==name and
                   (tag=="all" or v["executed"]>0 and tag in ("supported",v["scene"],v["condition"]))]
            check(sub and len({(v["family"],v["condition"]) for v in sub})==len(sub), "Missing cell")
            yield dict(scope=tag,rule=name,cells=len(sub),executed=sum(v["executed"] for v in sub),
                       failed=sum(v["fail"] for v in sub),**{k:mean(v[k] for v in sub) for k in METRICS})


def tidy(rows):
    return [{k:round(v,6) if isinstance(v,float) else v for k,v in row.items()} for row in rows]


def build():
    book = library()
    flight = vehicle()
    train, test = train_clocks(),test_clocks()
    check(len(train)==10 and max(r.block for r in train)<min(r.block for r in test), "Timing overlap")
    cells,decisions,stress = [],[],[]
    for offer in sorted(book,key=lambda v:v.label):
        for condition in CONDITIONS:
            nominal, clock, faults = cell(offer,condition,flight,train,test)
            cells.extend(nominal)
            if clock:
                decisions.append(clock)
                stress.extend(faults)
    check(len(cells)==24*len(CONDITIONS)*len(ROUTES) and len(stress)==len(decisions)==92,
          "Missing ordinary tasks")
    return dict(CELLS=tidy(cells),SUMMARY=tidy(summaries(cells)),FAULTS=stress,DECISIONS=tidy(decisions))


def check_public(base=PAGES):
    import csv
    def load(name):
        with Path(str(base)+name+".csv").open() as stream:
            return list(csv.DictReader(stream))
    cells = []
    for item in load("CELLS"):
        for key in METRICS:
            item[key] = float(item[key])
        for key in ("executed","fail"):
            item[key] = int(item[key])
        cells.append(item)
    check(len(cells)==24*4*len(ROUTES) and all(v["condition"] in CONDITIONS and v["rule"] in ROUTES and
          v["executed"] in (0,240) and 0<=v["fail"]<=v["executed"] and
          v["executed"]==240*int(v["plan"]!="unsupported") and
          (v["executed"] or (v["seconds"]==DEADLINE and not v["passed"])) for v in cells),
          "Incorrect public coverage")
    previous = load("SUMMARY")
    expected = list(summaries(cells))
    check(len(expected)==len(previous),"Missing public summary")
    for row, prior in zip(expected,previous):
        check(all((abs(v-float(prior[k])) < 2e-6 if k in METRICS else str(v)==prior[k])
                  for k,v in row.items()),"Summary not supported by cells")
        if row["scope"] in ("supported","all"):
            print("%s %s %.3fs %.3f waits %.2f calls" % (
                  row["scope"],row["rule"],row["seconds"],row["wait"],row["requests"]))
    counts = load("FAULTS")
    status = load("DECISIONS")
    keys = {(v["family"],v["condition"]) for v in cells if v["executed"]}
    check(len(keys)==len(status)==len(counts)==92 and all(
          {(v["family"],v["condition"]) for v in rows}==keys for rows in (status,counts)),
          "Missing checks")
    for r in counts:
        for fault in VERSIONS[1:]:
            check(int(r[fault+"_attempts"])*5==int(r["paths"]) and
                  0<=int(r[fault+"_passed"])<=int(r[fault+"_attempts"]),"Missing outage stress")
    print("Distinct action programs executed",sum(int(r["paths"]) for r in counts),
          "failed",sum(int(r["failed"]) for r in counts))
    print("Choices",dict(Counter(r["choice"] for r in status)))


def main():
    cli = ArgumentParser(description=__doc__)
    g = cli.add_mutually_exclusive_group()
    g.add_argument("--write", type=Path,help="Create a new local output prefix, no overwrites")
    g.add_argument("--verify",action="store_true",help="Rebuild from private timing and language sources")
    opt = cli.parse_args()
    if opt.write is None and not opt.verify:
        return check_public()
    start = perf_counter()
    data = build()
    prefix = opt.write or PAGES
    for tag, rows in data.items():
        out = Path(str(prefix)+tag+".csv")
        if opt.verify:
            import csv
            with out.open() as handle:
                expected = list(csv.DictReader(handle))
            check(len(rows)==len(expected),"Missing comparison")
            for v, prior in zip(rows,expected):
                check(all(str(x)==prior[k] for k,x in v.items()
                          if k not in ("build_ms","fee_ms","max_event_ms","clock_excess")),
                      "Changed deterministic output")
        else:
            with out.open("x") as handle:
                handle.write(serialize(rows))
    check_public(prefix)
    print("Local CPU study wall %.2fs" % (perf_counter()-start))


if __name__ == "__main__":
    main()
