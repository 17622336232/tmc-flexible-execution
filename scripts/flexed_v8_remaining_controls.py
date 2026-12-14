"""Controlled real-loop tests after a returned single read.

All first-stop priorities, second suggestions, releases and observations
in this file are synthetic. The 120 ordinary two-order questions are an
exhaustive control grid, not model responses or independent missions.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import permutations
from pathlib import Path
from time import sleep
from unittest.mock import patch

from research.flexed_v8 import remaining_order as policy
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.flexed_v8_remaining import HISTORY,VALIDATION,POINTS,SITES
from scripts.flexed_v8_same_grant import Corridor
from scripts.flexed_v8_sweep_lab import Respond,trial
from scripts.flexed_v8_diagnostics import write


def late_stop():
    """Use the real Flight.move and leg with a controlled public map."""
    from tempfile import TemporaryDirectory
    from time import monotonic
    from types import SimpleNamespace
    from scripts.flexed_v8_row import Flight,stops
    from research.flexed_v8.referee import lines
    from research.flexed_v8.mobile import distance
    poses=stops(6)
    class Interface:
        active="D3"
        def snapshot(self):
            p=poses[self.active]
            return dict(position={k:p[k] for k in "xyz"},yaw=p["yaw"])
        def check_goal(self,target):
            if ((self.active=="S5" and target in (poses["S6"],poses["D6"])) or
                    distance(poses[self.active],target)>4.5):
                exc=ValueError("Unseen corridor")
                exc.code="goal_unobserved"
                exc.evidence={"map_query_reason":"not_known_free"}
                raise exc
        def move(self,target):
            self.check_goal(target)
            self.active=next(k for k in poses if target==poses[k])
            return self.snapshot()
    with TemporaryDirectory() as name:
        f=Flight.__new__(Flight)
        f.platform=p=Interface()
        p.adapter=p
        f.trail=SimpleNamespace(points=[],saturated=False,record=lambda x:None)
        f.root=Path(name)
        f.epoch="test"
        f.until=monotonic()+80
        f.motion=0.
        f.goals=poses
        f.active="D3"
        f.blocked=False
        f.visited={k:poses[k] for k in SITES}
        try:
            f.move("D6")
        except ValueError as err:
            return dict(last=f.active,measured=p.active,reason=str(err),events=[
                  [q["event"],q.get("key")]for q in lines(f.root/"flight.jsonl")if "key" in q])
    raise ValueError("Expected refusal at the waypoint")


def exercise(h,a,b,c,mode="matched",case="normal",delay=0.,missed=()):
    if len({a,b,c})!=3 or not {a,b,c}<=set(POINTS):
        raise ValueError("Three distinct available stations required")
    class Rig(Corridor):
        interrupted=False
        def query(self,p):
            # The intended perturbation concerns only the first waypoint
            # immediately after a. A later trip from b is a separate test.
            during_change=self.route[-2:]==[a,"via-S5"]
            if ((case=="later-refusal" or case in ("late-block","no-return") and during_change)
                    and self.active=="S5" and p==self.goals[c] and not self.interrupted):
                self.interrupted=True
                raise ValueError("Map changed at a confirmed stop")
            if case=="no-return" and self.interrupted and self.active=="S5" and p==self.goals[a]:
                raise ValueError("Cannot restore on a changed map")
            if self.active==a and self.goals[c]==p:
                if case=="blocked":
                    raise ValueError("No live passage")
                if case=="expiry":
                    sleep(.05)
            return super().query(p)
    class Model(Respond):
        def __init__(self,*args):
            super().__init__(*args)
            self.scope["on_order"]="any_released"
            if case=="no-order":
                self.scope.pop("on_order")
            if case=="no-delay":
                self.scope.pop("on_owed")
        def request(self,prompt,data,images):
            result=super().request(prompt,data,images)
            here=data["geometry"]["station"]
            if here=="S6" and not any(k.startswith("D") for k in self.done):
                if not all(k in self.done for k in SITES) or not self.done.get("S"+a[1:]):
                    raise ValueError("Priority before the release")
                # Only this first action is urgent. The returned first
                # number supplies a fresh choice at the second boundary.
                result["action"]=dict(type="move",goal=a,immediate=True)
            if here==a and a in self.done and b not in self.done and c not in self.done:
                result["action"]=dict(type="move",goal=b)
                if case=="urgent":
                    result["action"]["immediate"]=True
                if case=="cancel":
                    result["work"]=dict(self.scope,on_order="cancel")
                if case=="cancel-delay":
                    result["work"]=dict(self.scope,on_owed="cancel")
                if case=="pinned":
                    result["work"]=dict(self.scope,sweep=list(SITES)+[b,c])
            return result
    cfg=read("config/flexed_v8_pressure_08.json")
    opt=dict(cfg["policy"],revisit_order=mode!="off",match_return_windows=mode!="guarded",
             nearest_only=mode=="nearest")
    if case=="high-risk":
        opt["ordering_extra_risk"]=.1
    orig=policy.choose
    def equivalent(s,goal,goals,prior,settings,kind):
        return orig(s,goal,goals,prior,settings,mode if mode in ("shortest","home-last") else kind)
    with patch.object(policy,"choose",equivalent):
        row=trial(h,bits=tuple(k in (a,b,c) for k in POINTS),missed=missed,behavior="returned-"+case,
                  flight_type=Rig,actor_type=Model,delay=delay,**opt)
    reviews=row["remaining_orders"]
    sequence=[v for v in row["order"] if v.startswith("D")]
    return dict(mode=mode,case=case,misses=list(missed),current=a,suggested=b,alternative=c,
                complete=row["complete"],visits=sequence,route=row["order"],asked=row["questions"],
                fields=row["records"],calls=row["dispatches"],reviews=reviews,advances=row["advances"],
                outcomes=row["order_outcomes"],
                proposed=bool(reviews and reviews[0]["selected"]!=b),
                applied=any(x["event"]=="remaining-order-arrived" for x in row["order_outcomes"]),
                check_ms=sum(v["compute_s"]*1000 for v in reviews))


def controls(h):
    for mode in ("matched","nearest","shortest"):
        for case in ("normal","no-order","no-delay","urgent","cancel","cancel-delay","pinned",
                     "blocked","expiry","high-risk","late-block"):
            yield exercise(h,"D3","D1","D6",mode,case)
    for missing in (("D3",),("D6",),("D1",),("D6","D6","D6"),("D3","D6","D1")):
        yield exercise(h,"D3","D1","D6",missed=missing)
    for case in ("normal","cancel","urgent"):
        yield exercise(h,"D3","D1","D6",case=case,delay=.05)


def check(h,grid):
    results=[]
    for (a,b,c) in permutations(POINTS,3):
        fixed=grid[a,b,c]
        for rule in ("matched","guarded","nearest","shortest","home-last","off"):
            v=exercise(h,a,b,c,rule)
            target=fixed["choices"]["unchanged" if rule=="off" else rule]
            actual=next((x for x in v["visits"] if x!=a),None)
            v.update(expected=target,actual=actual,coincides=target==actual)
            results.append(v)
    return results


def revisit(ep,mode,h):
    """Only historical receipts through the first divergence, no RPC.

    The new price is an explicit retrospective intervention. Exclude the
    current workload from training rows. Original non-clock prompts, photos,
    grants and motion must still match before another reply can be used.
    """
    from scripts.flexed_v8_prefix_clock import branch
    from research.flexed_v8 import many_released
    local=ep.parent.name
    proposed={k:h[k] for k in ("legs","photos","mobile","entry_outage","release_routes","tail_transfers")}
    if any("pressure" in x["block"] for x in proposed["mobile"]) or local not in ("row-pressure07","row-pressure08"):
        raise ValueError("Mixed calibration units")
    proposed["tail_windows"]=[e for e in h["tail_windows"] if e["group"]!=local]
    fn=policy.choose
    first=many_released.choose
    trail=[]
    def append(stage,s,goal,x):
        trail.append(dict(event=stage,source=s.at,asked=goal,selected=x["selected"],
                          why=x["why"],gain=x.get("price",{}).get("gain_s")))
    def cost(s,b,goals,old,opt,kind):
        info=old if mode=="archived-costs" else proposed
        role=mode if mode in ("nearest","shortest") else kind
        x=fn(s,b,goals,info,opt,role)
        append("after-read",s,b,x)
        return x
    def initial(s,b,goals,old,opt,kind):
        if mode=="new-first":
            available=dict(old,release_routes=h["release_routes"],
                           many_read_updates=[q for q in h["many_read_updates"] if q["group"]!=local])
            x=first(s,b,goals,available,dict(opt,service_envelope=True,three_service=True,
                                          cover_both_tails=True),kind)
        else:
            x=first(s,b,goals,old,opt,kind)
        append("survey",s,b,x)
        return x
    with patch.object(policy,"choose",cost),patch.object(many_released,"choose",initial):
        x=branch(ep,settings=dict(revisit_order=mode!="unchanged",match_return_windows=True))
    return dict(group=local,ep=ep.name,mode=mode,choices=trail,branch=x)


def prefixes(h):
    from scripts.flexed_v8_mobile_analysis import BASE
    rows=[]
    for group in ("row-pressure07","row-pressure08"):
        p=BASE/group/"flexed"
        for m in ("unchanged","archived-costs","retrospective","nearest","shortest","new-first"):
            v=revisit(p,m,h)
            rows.append(v)
            x=v["branch"]
            print(group,m,x["calls"],x["supported"],x.get("reason"),
                  [(r["asked"],r["selected"],r["why"]) for r in v["choices"]])
    return rows


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--prefixes",action="store_true")
    args=parser.parse_args()
    if args.out.exists():
        parser.error("Existing evidence")
    manifest=VALIDATION/"registration.json"
    reg=read(manifest)
    if digest(HISTORY)!=reg["files"][str(HISTORY)]:
        parser.error("Changed comparison prior")
    h=read(HISTORY)
    if args.prefixes:
        write(args.out,dict(source=digest(Path(__file__)),decision=digest(Path(policy.__file__)),
              registration=digest(manifest),rows=prefixes(h),scope="Separate development replay. "
              "Public distance surrogate only. No changed-path response, timing or new result."))
        raise SystemExit(0)
    grid={(r["at"],r["suggested"],r["other"]):r for r in reg["choices"]}
    trials=check(h,grid)
    guards=[]
    failures=[]
    try:
        for v in controls(h):
            guards.append(v)
    except Exception as exc:
        failures.append(dict(stage="guards",index=len(guards),error=type(exc).__name__,why=str(exc)[:160]))
    # Keep two explicit negative demonstrations separate from the grant tests.
    for mode,case in (("matched","no-return"),("nearest","later-refusal")):
        try:
            v=exercise(h,"D3","D1","D6",mode,case)
            failures.append(dict(mode=mode,case=case,completed=v["complete"],visits=v["visits"]))
        except (RuntimeError,ValueError) as exc:
            failures.append(dict(mode=mode,case=case,completed=False,error=type(exc).__name__,why=str(exc)[:160]))
    write(args.out,dict(source=digest(Path(__file__)),decision=digest(Path(policy.__file__)),
         registration=digest(manifest),cases=trials,guards=guards,exceptions=failures,
         scope="Controlled priorities and synthetic releases. No real service latency or field results."))
    print(len(trials),Counter((r["complete"],r["coincides"]) for r in trials))
    print(len(guards),Counter((r["complete"],r["applied"]) for r in guards))
    print(failures)
    if any(e.get("stage") for e in failures):
        raise RuntimeError("A guard control failed, retained partial output")
