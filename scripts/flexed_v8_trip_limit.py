"""Post-delivery event envelopes for the seven complete V8 missions.

The evaluator sees the set of tasks that were actually required. Its output
is not a policy, permission or pre-dispatch estimate. The virtual bounds
are confined to these camera shapes, clocks and terminal travel rules.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from math import fsum, inf, isfinite
from pathlib import Path
from time import perf_counter
from scripts import flexed_v8_offline_panel as panel

LOCK = "f08606332ae27fdd8883e2381456472314de2b047c1b62804d02adeede95d0cf"
JOURNAL = "9265aeeb4364a056c278c034e27bb6d763eac10a92a45e9ab687a22217fcb5bb"


@dataclass(frozen=True)
class Instrument:
    front: tuple                    # Actual ordered observations, including early stop
    details: tuple                  # Only the actual outstanding fields
    gate: str                       # all, local, independent
    primary: tuple                  # (service, upload) for each primary request
    secondary: tuple                # (service, upload), common to released details

    def __post_init__(self):
        if (self.gate not in ("all","local","independent") or not self.front
                or len(self.primary) not in (1,len(self.front))
                or len(set(self.front+self.details)) != len(self.front)+len(self.details)
                or any(k not in ("S1","S2","S3","S4") for k in self.front)
                or any(k[0]!="D" or "S"+k[1:] not in self.front for k in self.details)
                or not all(0<=u<=d<=45 and d>0 for d,u in (*self.primary,self.secondary))):
            raise ValueError("Unsupported issued tasks or service")

    @property
    def grouped(self):
        return len(self.primary)==1 and len(self.front)>1


class Motion:
    """Full action medians and their optimistic metric closure."""
    def __init__(self, flights, shots, splits):
        self.flights = dict(flights)
        self.shots = dict(shots)
        self.splits = dict(splits)
        if (not self.shots or "H" not in self.shots
            or any(not isfinite(x) or x<=0 for x in (*shots.values(),*flights.values()))
            or any(not 0<x<1 for x in splits.values())):
            raise ValueError("Unsupported motion calendar")
        shortest = {(a,b):0. if a==b else flights.get((a,b),inf) for a in shots for b in shots}
        # No incidental return through H. The final trip must be explicit.
        for k in shots:
            if k=="H":
                continue
            for a,b in shortest:
                shortest[a,b] = min(shortest[a,b],shortest[a,k]+shortest[k,b])
        self.shortest = shortest

    @classmethod
    def load(cls, route):
        visits, photos, splits = {},{},{}
        for (kind,a,b),rec in route.index.items():
            if rec["layouts"]<4:
                continue
            if kind=="photo":
                photos[a]=rec["median_s"]
            elif kind=="move":
                visits[a,b]=rec["median_s"]
                if rec["indirect"] and b!="H":
                    boundary=route.admission.get((a,b))
                    splits[a,b]=boundary["center"] if boundary else None
        # None means full motion is measured, no stop during service is proven.
        graph = cls(visits,photos,{k:v for k,v in splits.items() if v is not None})
        graph.indirect = {key for key,v in splits.items() if v is None}
        return graph

    def path(self, origin, dest, free, complete):
        """Earliest arrival. No motion if the input is still being written."""
        if (origin,dest) not in self.flights:
            return inf
        duration = self.flights[origin,dest]
        if (origin,dest) in getattr(self,"indirect",()):
            return free+duration
        if (origin,dest) in self.splits:
            if not complete:
                return free+duration
            head = duration*self.splits[origin,dest]
            return max(free,head)+duration-head
        return duration


def stages(job, seq):
    """Enumerate sequences of reading *sites* and their real dependencies."""
    i=0
    for k in seq:
        if k.startswith("S"):
            if job.front[i]!=k:
                raise ValueError("Changed primary order")
            ask = not job.grouped or i+1==len(job.front)
            duration,upload = job.primary[0 if job.grouped else i]
            i+=1
            yield k,ask,duration,upload,False
        else:
            if job.gate=="all" and i<len(job.front) or "S"+k[1:] not in job.front[:i]:
                raise ValueError("Unreleased close-up")
            yield k,True,*job.secondary,job.gate=="all" and seq.index(k)==len(job.front)


def on_site(job, motion, sequence):
    """A constrained hindsight diagnostic with no off-site dispatch.

    Every actual station is asked before leaving it (except within the
    four-photo question). Ingress to a collective follow-up needs all replies.
    Earlier local captures may be taken while waiting. A detail question
    still cannot be asked before the primary reply.
    """
    if (not sequence or sequence[0]!=job.front[0] or
            sorted(sequence)!=sorted(job.front+job.details)):
        raise ValueError("Changed duties")
    t=6.+motion.shots["H"]
    pos="H"
    available=t
    first_done=0
    for site,ask,duration,upload,gate in stages(job,sequence):
        if gate:
            t=max(t,available)
        end = motion.path(pos,site,max(0.,available-t),first_done==len(job.front))
        if not isfinite(end):
            return inf
        t += end+motion.shots[site]
        pos=site
        first_done+=int(pos.startswith("S"))
        if ask:
            start=max(t,available)
            t=start+upload
            available=start+duration
    return max(t,available)+motion.flights.get((pos,"H"),inf)


@lru_cache(None)
def feasible_orders(front, details, gate, interleave):
    """Keep front order and original first action. A detail is never inferred."""
    if gate=="all" or not interleave:
        return tuple(front+v for v in permutations(details))
    def paths(prefix,i,left):
        if not left:
            yield prefix+front[i:]
            return
        if i<len(front):
            yield from paths(prefix+(front[i],),i+1,left)
        for k in left:
            if gate=="independent" or "S"+k[1:] in prefix:
                yield from paths(prefix+(k,),i,tuple(x for x in left if x!=k))
    return tuple(paths(front[:1],1,details))


def finish_clock(released):
    """A single server with release times, ignoring extra precedence."""
    now=0.
    for t,work in sorted(released):
        if t<0 or work<0:
            raise ValueError("Invalid release")
        now=max(now,t)+work
    return now


def optimistic(job, motion, route):
    """Lower bound for this physical visit order, not an executable schedule.

    Contracting every upload out of the time line is exact for one server
    and a body blocked by uploads. We relax the other interactions: arbitrary
    interruptions, retention, and travel on the metric closure. The earliest
    possible primary receipts ignore contention from secondary reads. These
    are release lower bounds; the final single-server workload still counts
    ALL returns. A last reposition before the common return can only help.
    """
    paid = fsum(u for _,u in job.primary)+len(job.details)*job.secondary[1]
    primary_return, charge, duties = {},0.,[]
    pos="H"
    t=0.
    i=0
    for k in route:
        if k.startswith("D") and job.gate=="all":
            if i!=len(job.front):
                raise ValueError("Premature collective movement")
            t=max(t,charge)
        t += motion.shortest[pos,k]+motion.shots[k]
        pos=k
        if k.startswith("S"):
            if job.front[i]!=k:
                raise ValueError("Different primary sequence")
            i+=1
            if job.grouped and i<len(job.front):
                continue
            d,u=job.primary[0 if job.grouped else i-1]
            duties.append((t,d-u))
            charge=max(t,charge)+d-u
            for target in (job.front if job.grouped else (k,)):
                primary_return[target]=charge
        else:
            parent="S"+k[1:]
            if job.gate!="independent" and parent not in primary_return:
                raise ValueError("Unjustified service")
            start=max(t,charge if job.gate=="all" else 0. if job.gate=="independent"
                      else primary_return[parent])
            duties.append((start, job.secondary[0]-job.secondary[1]))
    if i!=len(job.front) or len(duties)!=len(job.primary)+len(job.details):
        raise ValueError("A duty was omitted")
    receipt=finish_clock(duties)
    last=min(max(t+motion.shortest[pos,other], receipt)+motion.shortest[other,"H"]
             for other in motion.shots if other!="H")
    return motion.shots["H"]+6.+paid+last


def options(job, motion):
    # Three envelopes. The two on-site alternatives still bind a local
    # image to the actual station, so "independent" only widens the bound.
    details=tuple(sorted(job.details))
    post=feasible_orders(job.front,details,job.gate,False)
    gate="all" if job.gate=="all" or job.grouped else "local"
    direct=feasible_orders(job.front,details,gate,True)
    routes=feasible_orders(job.front,details,job.gate,True)
    best_late=min((on_site(job,motion,s),s) for s in post)
    best_any=min((on_site(job,motion,s),s) for s in direct)
    relaxed=min(optimistic(job,motion,s) for s in routes)
    if not isfinite(best_any[0]) or relaxed>best_any[0]+.00001 or best_any[0]>best_late[0]+.00001:
        raise ValueError("Order lower bound violated")
    return best_late,best_any,relaxed,len(routes)


def validate_visit(row, clock, admissions, short):
    """Conserve movement, every paid shutter, CPU intervals and full duration."""
    travel=0.
    shots=clock.shots["H"]
    pos="H"
    legs=row["legs"]
    if not legs or legs[-1]!="H" or "H" in legs[:-1]:
        raise ValueError("Missing home")
    visited=[]
    i=0
    splits=0
    while i<len(legs):
        dest=legs[i]
        i+=1
        if i<len(legs):
            stop=admissions.get((pos,legs[i]))
            if stop and stop["via"]==dest:
                splits+=1
                dest=legs[i]
                i+=1
        travel+=clock.flights[pos,dest]
        if dest!="H":
            visited.append(dest)
            shots+=clock.shots[dest]
        pos=dest
    extra=Counter(visited)-Counter(x for group in row["observed"] for x in group)
    unused=1+len(visited)-row["shots"]
    if unused:
        if not short or unused!=1 or sum(extra.values())!=1:
            raise ValueError("Unexplained missing shutter")
        v,=extra
        if not v.startswith("S"):
            raise ValueError("Early stop mismatch")
        shots-=clock.shots[v]
    if (not row["reviewed"] or not row["complete"] or row["actual_requests"]
            or row["thin"] or row["missing"] or abs(travel-row["travel"])>.00001
            or abs(travel+shots+row["wait"]+row["cpu_ms"]/1000.-row["elapsed"])>.00001
            or row["calls"]!=1+len(row["clock_receipts"]) or travel>240 or
            row["observed"]!=[v[0] for v in row["clock_receipts"]]
            or abs(row["wait"]+row["overlap"]+row["cpu_hidden_ms"]*.001-6.
                    -sum(g[1] for g in row["clock_receipts"]))>.00001):
        raise ValueError("Unbalanced trajectory")
    return splits,unused


def workload(row,sensor):
    front=tuple(v for batch in row["observed"] for v in batch if v[0]=="S")
    details=tuple(v for batch in row["observed"] for v in batch if v[0]=="D")
    joint=getattr(sensor,"collective",False)
    separate=getattr(sensor,"pair_sources",False)
    if not (joint or separate or getattr(sensor,"precollect",False)):
        raise ValueError("Unexpected permissions")
    clocks=[]
    second=set()
    for sites,d,u,_ in row["clock_receipts"]:
        if all(k[0]=="S" for k in sites):
            if len(sites) not in (1,4):
                raise ValueError("New width")
            clocks.append((d,u))
        elif len(sites)==1 and sites[0][0]=="D":
            second.add((d,u))
        else:
            raise ValueError("Mixed request")
    if (len(second)>1 or len(front)+len(details)!=sum(map(len,row["observed"]))
            or not getattr(sensor,"single_target",False) and len(front)!=4):
        raise ValueError("Unexpected coverage")
    return Instrument(front,details,"all" if joint else "independent" if separate else "local",
                      tuple(clocks),next(iter(second),(1.,0.)))


def materialize():
    from scripts import flexed_v8_role_support as control
    from scripts.flexed_v8_integrated import parameters
    from scripts.flexed_v8_waypoint_trial import Routes
    from scripts.flexed_v8_slot_series import digest, identity, lines, sealed
    if digest(Path("docs/FLEXED_V8_TRIP_LIMIT.md"))!=LOCK or digest(control.TARGET)!=JOURNAL:
        raise ValueError("Changed base")
    # The earlier exporter checked the complete signed reference. Only read
    # it, checking the exact same journal without rebuilding any prices.
    stamp = lines(Path(str(control.TARGET)+".times"))[-1]
    source = lines(control.TARGET)
    data,_ = sealed(control.TARGET, list(map(identity,source)),stamp["build"])
    base = sorted((r for r in data if r["arm"]=="shape-80"),key=identity)
    panel_rows = panel.read_panel()
    if len(base)!=len(panel_rows) or len(source)!=650:
        raise ValueError("No matched programs")
    past = parameters(80)
    clocks={}
    for n,(cfg,menus,offer,calendar,stops,_) in past.items():
        p=menus["flexed"].settings
        rules=p["timing_scope"]
        if (not rules.independent_follow or not rules.defer or
                offer["work"].get("after_survey") or any(k in offer["work"] for k in
                                                         ("on_read","on_follow","sweep"))):
            raise ValueError("A hard order was changed")
        original=Routes(calendar,cfg["transfer"]["scene"],stops)
        clocks[n]=p["inspection"],Motion.load(original),original.admission
    for r,e in zip(base,panel_rows):
        n=r["task"]
        if n!=e["task"] or r["elapsed"]!=e["flexed_cost"] or r["wait"]!=e["flexed_wait"]:
            raise ValueError("Different order across journals")
        sensor,clock,stops=clocks[n]
        via,skip=validate_visit(r,clock,stops,getattr(sensor,"single_target",False))
        task=workload(r,sensor)
        post,anywhere,relaxed,paths=options(task,clock)
        if relaxed>r["elapsed"]+.00001:
            raise ValueError(("Bound does not include observed route",n,relaxed,r["elapsed"]))
        yield dict(e,late_s=post[0],insert_s=anywhere[0],relaxed_s=relaxed,
                   counted_orders=paths,waypoints=via,skipped=skip,
                   insert_change=int(anywhere[0]<post[0]-.00001),
                   short_work=len(task.details),extra_shutter=r["shots"]-1-len(task.details)-len(task.front),
                   local_route_diff=int(post[1]!=task.front+task.details))


def report(data):
    if len(data)!=490:
        raise ValueError("Incomplete calendar read")
    for n in (0,*panel.TASKS):
        for drop in (0,1,2,3):
            rows=[x for x in data if n in (0,x["task"]) and x["clock"]!=drop]
            if not rows:
                raise ValueError("Lost clock")
            def avg(k):
                return panel.weighted(rows,lambda r:r[k])
            yield dict(task=n,omitted_clock=drop,rows=len(rows),
                waypoints=sum(q["waypoints"] for q in rows),
                without_shutter=sum(q["skipped"] for q in rows),
                candidate_routes=sum(q["counted_orders"] for q in rows),
                flexed=avg("flexed_cost"),srdrone=avg("srdrone_cost"),typefly=avg("typefly_cost"),
                return_sr=avg("return_sr_cost"),return_tf=avg("return_tf_cost"),
                late=avg("late_s"),interleaved=avg("insert_s"),optimistic=avg("relaxed_s"),
                gap_late=avg("flexed_cost")-avg("late_s"),gap_insert=avg("late_s")-avg("insert_s"),
                upper_fixed=avg("flexed_cost")-avg("relaxed_s"),interleaving=avg("insert_change"),
                order_change=avg("local_route_diff"),extra_shutter=avg("extra_shutter"),
                slower_on_site=panel.weighted(rows,lambda r:r["flexed_cost"]<r["insert_s"]-.00001))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path)
    out=p.parse_args().out
    begin=perf_counter()
    values=[panel.archive.rounded(x) for x in report(list(materialize()))]
    for v in values:
        if not v["omitted_clock"]:
            print(v["task"],v["rows"],v["flexed"],v["late"],v["interleaved"],v["optimistic"])
    if out:
        panel.write(out,values,list(values[0]))
    print("offline_s",round(perf_counter()-begin,3))
