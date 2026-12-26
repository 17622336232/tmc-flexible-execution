"""Frozen physical clocks for sensitivity tests, isolated from robot valuation.

No pixels, prompts, returned facts, individual scores or layout contents.
A clock is a completed skill. Include intermediate waypoints in the same
elapsed time, and don't admit such a trip as a speculative direct leg.
"""
from argparse import ArgumentParser
from collections import defaultdict,Counter
from math import ceil,isfinite
from pathlib import Path
from statistics import median
from research.flexed_v8.referee import read,lines
from research.flexed_v8.mobile import distance
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_joint_protocol import BASE,ARM
from scripts.flexed_v8_stage_bank import HISTORY,layout_checks
from scripts.flexed_v8_material_ablation import BodyClock


def events(flight,goals):
    # Start with the actual H within the simulated admission tolerance.
    first=flight[0]
    if (first["event"]!="start" or set(goals)!=set(first["goals"])
            or any(first["goals"][k]!=v for k,v in goals.items() if k!="H")
            or distance(goals["H"],first["goals"]["H"])>.15):
        raise ValueError("Changes of task geometry require separate histories")
    pending=None
    total=0.
    legs=0
    pos="H"
    for event in flight[1:]:
        name=event["event"]
        if name in ("move_failure","camera_failure"):
            raise ValueError("Failure cannot be labelled a normal duration")
        if name not in ("move_start","move_end","camera_start","camera_end"):
            continue
        action,phase=name.split("_")
        k,t=event["key"],event["t"]
        if phase=="start":
            if pending:
                raise ValueError("Concurrent body requests")
            pending=action,k,t
            continue
        if not pending or pending[:2]!=(action,k) or not isfinite(t) or not t>pending[-1]:
            raise ValueError("Unbound or invalid action")
        d=t-pending[-1]
        pending=None
        if action=="camera":
            if k!=pos or legs or d<=0:
                raise ValueError("Camera taken during an unfinished trip")
            yield "photo",k,k,d,1
            continue
        total+=d
        legs+=1
        if k.startswith(("home-leg-","via-")):
            continue
        if k not in goals or k==pos:
            raise ValueError("Unexpected destination")
        yield "move",pos,k,total,legs
        pos=k
        total=0.
        legs=0
    if pending or legs:
        raise ValueError("Interrupted movement must have its own clock")


def archive():
    groups=defaultdict(lambda:defaultdict(list))
    compound=Counter()
    seen=set()
    for n in HISTORY:
        ep=BASE/("row-cross%02d"%n)
        reg=read(ep/"registration.json")
        cfg=reg["config"]
        if reg["world"] in seen:
            raise ValueError("Duplicate layout")
        seen.add(reg["world"])
        layout_checks(ep,cfg)
        scene=cfg["transfer"]["scene"]
        goals=BodyClock(Path("."),scene).goals
        for arm in ARM:
            flight=lines(ep/arm/"private/flight/flight.jsonl")
            for kind,a,b,t,legs in events(flight,goals):
                key=scene,kind,a,b
                groups[key][n].append(t)
                if legs>1:
                    compound[key]+=1
    for key in sorted(groups):
        scene,kind,a,b=key
        layouts=groups[key]
        counts=sum(map(len,layouts.values()))
        # Equal layout weight avoids quadruple counting a popular route.
        # A marginal slow clock is a stress test, not a tail joint law.
        ts=sorted(median(v) for v in layouts.values())
        yield dict(scene=scene,kind=kind,source=a,target=b,trips=counts,
                   layouts=len(layouts),indirect=compound[key],median_s=round(median(ts),8),
                   high_s=round(ts[ceil(.9*len(ts))-1],8))


class Calendar:
    """Simulation-only, immutable ex ante schedule. Fallback is explicitly counted."""
    def __init__(self,history,scene,price="median_s",*,veto=True):
        self.index={(x["kind"],x["source"],x["target"]):x for x in history if x["scene"]==scene}
        if not self.index or price not in ("median_s","high_s"):
            raise ValueError("Unsupported calendar")
        self.price,self.veto=price,veto
        self.stats=Counter()
        self.legs=[]

    def install(self,env):
        def check(goal):
            k,=[key for key,point in env.goals.items() if point==goal]
            row=self.index.get(("move",env.active,k))
            if self.veto and row and row["indirect"] and k!="H":
                self.stats["map_denials"]+=1
                raise ValueError("No certified single direct leg here")
            return True
        def clock(kind,a,b):
            row=self.index.get((kind,a,b))
            if kind=="move":
                self.legs.append((a,b))
            if not row:
                self.stats["fallbacks"]+=1
                return (.27 if kind=="photo" else distance(env.goals[a],env.goals[b])+(2. if b=="H" else 1.2))
            self.stats["measured"]+=1
            if row["layouts"]<4:
                self.stats["sparse"]+=1
            if row["indirect"] and b!="H":
                self.stats["routed"]+=1
            return row[self.price]
        env.action_clock=clock
        env.platform.check_goal=check


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("bank",type=Path)
    p.add_argument("--table",type=Path)
    args=p.parse_args()
    data=list(archive())
    if args.bank.exists():
        if read(args.bank)!=data:
            raise ValueError("Clock drift")
    else:
        write(args.bank,data)
    if args.table:
        save_table(args.table,data)
    print(len(data),sum(x["trips"] for x in data))
    for r in data:
        if r["indirect"] and r["target"]!="H":
            print(r)
