"""Independent serial reserve oracle for the four-station actuator.

No use of assessment labels or unreturned data. The environment cannot
advance beyond the first request write. The interpreter below does not
call Plan.next/route/active_bits, steps, reserve, or a price function.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass,replace
from itertools import product
import json
from math import ceil,dist,floor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from research.flexed_v8 import material_execution as work,conditional_choice as cc
from scripts.flexed_v8_integrated_trials import GROUPS,jobs,trial,lines,digest
from scripts.flexed_v8_program_order import save

LOCK="70a64415909963139dd4ab862c630671b73ab6c1ac8f9d2178d955e3d72769d2"
DIMS=("seconds","motion","sends")


class AtWrite(Exception):
    pass


def at_write(n):
    job=next(k for k in jobs() if k[0]==n and k[-1]=="flexed" and k[3]=="ordinary")
    snapshot=[]
    def halt(*args,**kwargs):
        p,f,l,b,s,c,o,age,allowed=args
        if (f or l or not b.pending or kwargs.get("stored") or kwargs.get("remote") or
             not b.repair_available or p.combine_follow or p.priority or p.immediate_follow or
             len(p.order)!=4 or p.split_at or not o["require_write"]):
            raise ValueError("Different starting point")
        snapshot.append((p,b,c.goals,o,tuple(allowed)))
        raise AtWrite()
    with patch.object(work,"select",halt):
        try:
            trial(job,None)
        except AtWrite:
            v,=snapshot
            return v
    raise ValueError("No supported write")


def alternatives(snapshot):
    p,b,g,o,allowed=snapshot
    group=p.next({},False)
    if group[-1]!=b.at:
        raise ValueError("Not at the site of the latest photograph")
    plans=[p.route({},z,False) for z in p.active_bits({})]
    options=(cc.Prefix("W"),)+tuple(cc.candidates(p,group,{},plans,allowed,b.at,False,(),o))
    for offer in options:
        alt=cc.local_order(p,group,offer,o)
        if not set(offer.visits)<=set(allowed) or alt.order!=p.order:
            raise ValueError("Inconsistent delegation")
        yield alt,offer


def legal_outcomes(p):
    for bits in product((False,True),repeat=len(p.order)):
        if p.named and sum(bits)>1 or p.collective and not any(bits):
            continue
        yield bits


def instructions(p,bits,defer):
    """Separate immediate, collective and named work; no predicted release."""
    if any(type(b) is not bool for b in bits) or len(bits)!=len(p.order):
        raise ValueError("Incomplete camera coverage")
    triggered={"D"+s[1:] for s,v in zip(p.order,bits) if v}
    costs=[]
    if p.batch:
        costs.append(tuple(p.order))
    else:
        for s,yes in zip(p.order,bits):
            costs.append((s,))
            if yes and (p.named or not p.collective and not defer):
                costs.append(("D"+s[1:],))
                if p.named:
                    return tuple(costs)
    if p.batch or p.collective or defer:
        costs.extend((d,) for d in p.follow if d in triggered)
    return tuple(costs)


@dataclass(frozen=True)
class Budget:
    seconds: float
    motion: float
    sends: int

    @classmethod
    def maximum(cls,rows):
        rows=list(rows)
        return cls(*(max(getattr(r,k) for r in rows) for k in DIMS))

    def admits(self,frame):
        return all(getattr(self,k)<=getattr(frame,k) for k in DIMS)

    def export(self,prefix):
        return {prefix+"_"+k:getattr(self,k) for k in DIMS}


def enumerate_work(route,departure,goals,options,repair):
    """Enumerate each completed prefix and all declared recovery paths.

    The in-flight service is counted once, with the original service
    bound, including on a failed handback. Assume zero overlap. This is
    the actuator's reservation envelope, not an expected time.
    """
    def link(a,b):
        if a==b:
            return 0
        pa,pb=[tuple(goals[k][v] for v in "xyz") for k in (a,b)]
        limit=dist(pa,pb)-.5+.21
        possible={k for k in goals if k.startswith("S") and k not in {a,b}
                 and dist(tuple(goals[k][v] for v in "xyz"),pb)<=limit}
        return 1+len(possible)

    def expense(events):
        # Confirmation reserves an extra service and an exposure. There
        # is one further transfer slot even after a consumed clarification.
        commands=list(events)+["capture","read"]*(1+int(repair))
        elapsed=2*options["check_bound"]+options["home_bound"]
        flight=options["home_bound"]
        calls=0
        for e in commands:
            elapsed+=options["check_bound"]
            if e=="fly":
                elapsed+=options["move_bound"]
                flight+=options["move_bound"]
            elif e=="capture":
                elapsed+=options["photo_bound"]
            elif e=="read":
                elapsed+=options["service_bound"]+options["check_bound"]
                calls+=1
            else:
                raise ValueError("Undeclared operation")
        return Budget(elapsed,flight,calls)

    start=route[0][-1]
    future=route[1:]
    for end in range(1+len(departure)):
        pre=["read"]
        at=start
        for j,where in enumerate(departure[:end]):
            # The first pending launch is atomic, subject to the
            # separate live validation. A second one has its own bound.
            pre.extend(["fly"]*(1 if not j else link(at,where)))
            pre.append("capture")
            at=where
        yield "handback",end,expense(pre+["fly"]*link(at,start))
        stock=(() if not future or len(future[0])!=1 else
                 tuple(site for site in departure[:max(end-1,0)] if site==future[0][0]))
        for available in ((),stock) if stock else ((),):
            sequence=pre[:]
            k=at
            for group in future:
                for dest in group:
                    if dest in available and len(group)==1:
                        continue
                    sequence.extend(["fly"]*link(k,dest))
                    sequence.append("capture")
                    k=dest
                sequence.append("read")
            yield "stored" if available else "ordinary",end,expense(sequence)


def verify(snapshot,logical,offer):
    _,frame,goals,config,allowed=snapshot
    if not config.get("cover_custody_loss"):
        raise ValueError("Inactive expiry check")
    full={}
    for bits in legal_outcomes(logical):
        program=instructions(logical,bits,offer.later)
        full[bits]=(program,list(enumerate_work(program,offer.visits,goals,
                                                config,frame.repair_available)))
    actual={tuple(world[k] for k in logical.order):logical.route({},world,offer.later)
            for world in logical.active_bits({})}
    if {k:v[0] for k,v in full.items()}!=actual:
        raise ValueError("Different conditional program")
    peak=Budget.maximum(cost for _,rows in full.values() for why,j,cost in rows)
    weak=Budget.maximum(cost for bits,(_,rows) in full.items() if sum(bits)<=1
                         for why,j,cost in rows)
    return actual,full,weak,peak


def evaluated(snapshot,offer,tours):
    _,frame,goals,options,_=snapshot
    def cost(f,m=0.04):
        now=perf_counter()
        r=cc.reserve(tours,f,goals,options,offer,until=now+m)
        return r,1000*(perf_counter()-now)
    first,ms=cost(frame)
    if "seconds" not in first or not ms<40.:
        raise ValueError("No finished proof")
    declared=Budget(*(first[k] for k in DIMS))
    for attr in DIMS:
        critical=getattr(declared,attr)
        for v in (critical-1,critical,critical+1):
            # The other axes remain at least as large as this conditional
            # certificate for the boundary check only.
            ext=replace(frame,**{k:max(getattr(declared,k),getattr(frame,k)) for k in DIMS})
            changed=replace(ext,**{attr:v})
            result,t=cost(changed)
            if result["ok"]!=declared.admits(changed) or not t<40.:
                raise ValueError("Boundary mismatch")
    return first,declared,ms


def row(n,snapshot,p,action):
    _,frame,goals,opt,allowed=snapshot
    programs,traces,individual,exact=verify(snapshot,p,action)
    result,declared,ms=evaluated(snapshot,action,set(programs.values()))
    for (w,path) in programs.items():
        # Independently compare every branch, not only their common maximum.
        target=Budget.maximum(c for _,_,c in traces[w][1])
        proof=cc.reserve({path},frame,goals,opt,action)
        if not all(proof[k]==getattr(target,k) for k in DIMS):
            raise ValueError("Changed subcase")
    causal=Counter(why for bits,(_,rows) in traces.items() for why,end,b in rows)
    return dict(task=n,offer=action.label,depart=" ".join(action.visits),delayed=action.later,
            current=frame.at,authorized=" ".join(sorted(allowed)),collective=p.collective,named=p.named,
            conditions=len(programs),one=sum(sum(z)<=1 for z in programs),path_count=len(set(programs.values())),
            states=sum(causal.values()),handbacks=causal["handback"],reuse=causal["stored"],
            initial_ok=result["ok"],reason=result["reason"],actual_free=frame.sends-1,
            hold=declared.sends-1,**individual.export("single"),**declared.export("joint"),**exact.export("all"),
            remainder_s=floor(frame.seconds),remainder_motion=floor(frame.motion),
            remainder_calls=frame.sends,ms=ms)


def capture(path):
    if digest(Path("docs/FLEXED_V8_JOINT_LOAD_PROTOCOL.md"))!=LOCK:
        raise ValueError("Different design")
    with path.open("x") as f:
        for n in GROUPS:
            state=at_write(n)
            for p,a in alternatives(state):
                print(json.dumps(row(n,state,p,a),allow_nan=False),file=f,flush=True)
    print(digest(path))


ARCHIVE="a2ade9961e027617668896f5302c64014076b0f5d5480d81604b23685cd732a9"


def thresholds(row):
    available={"seconds":row["remainder_s"],"motion":row["remainder_motion"],
               "sends":row["remainder_calls"]}
    def first(column,k):
        if any(row[column+"_"+j]>available[j] for j in DIMS if j!=k):
            return available[k]+1
        return min(available[k]+1,ceil(row[column+"_"+k]))
    for k in DIMS:
        total=available[k]+1
        weak,actual,oracle=(first(c,k) for c in ("single","joint","all"))
        yield dict(task=row["task"],option=row["offer"],axis=k,total=total,
             single=weak if weak<total else None,joint=actual if actual<total else None,
             oracle=oracle if oracle<total else None,
             single_admit=total-weak,joint_admit=total-actual,true_admit=total-oracle,
             single_unsupported=max(0,oracle-weak),joint_unsupported=max(0,oracle-actual),
             joint_missed=max(0,actual-oracle))


def reason_inventory():
    from scripts.flexed_v8_forward_history import FULL,root
    counts=Counter()
    for n in FULL:
        home=root(n)/"flexed"
        k="private/robot/scheduler.jsonl"
        signed=json.loads((home/"digests.json").read_text())
        if k not in signed and not (home/k).exists():
            continue
        if signed.get(k)!=digest(home/k):
            raise ValueError("Unsealed scheduler")
        for entry in lines(home/k):
            checks=entry.get("checks")
            if entry.get("event")=="selection" and isinstance(checks,dict):
                counts.update(v.get("reason") for v in checks.values() if isinstance(v,dict))
    return counts


def report(path,prefix):
    if digest(path)!=ARCHIVE:
        raise ValueError("Changed reference trial")
    rows=lines(path)
    if len(rows)!=31 or {r["task"] for r in rows}!=set(GROUPS):
        raise ValueError("Changed decision set")
    original=reason_inventory()
    if original!={"joint":534}:
        raise ValueError("Changed earlier coverage")
    for r in rows:
        if not all(r["single_"+k]<=r["all_"+k]==r["joint_"+k] for k in DIMS):
            raise ValueError("Mismatch against serial envelope")
    axes=[x for r in rows for x in thresholds(r)]
    save(prefix,"LOADS",rows)
    save(prefix,"AXES",axes)
    for k in DIMS:
        terms=[v for v in axes if v["axis"]==k]
        print(k,{x:sum(t[x] for t in terms) for x in
         ("total","single_unsupported","single_admit","joint_admit","joint_unsupported","joint_missed")})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--read",type=Path)
    args=p.parse_args()
    if args.read:
        report(args.path,args.read)
    else:
        capture(args.path)
