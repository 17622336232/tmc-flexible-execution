"""Approach a local authorized view and continue during the same real slot.

The main contrast fixes the ordinary offer's widths for mechanism isolation
and changes only conditional reuse. No external calls or replacement of
missing historical readings. A historical primary service defines the
emulator timing only, never the return value or the robot's estimate.
"""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
from statistics import mean
import json

from research.flexed_v8.panel_timing import typed,valid_shape
from scripts.flexed_v8_choice_history import snapshots,records,assemble,sequences,instruction
from scripts.flexed_v8_width_control import (GROUPS,SOURCES,entry,study,controls,archive,
               Calendar,prior,read,BANK,Camera,PHASES,replay,masks,save_table)
from scripts.flexed_v8_field_protocol import ARM
from scripts.flexed_v8_preference_control import observed

TASKS=(82,83,85,86)
PROFILES=(1.5,4.5,8.5,14.)
VARIANTS={"old":{},"retain":dict(retained_group=True),
          "order":dict(retained_group=True,price_collection=True),
          "without-P":dict(retained_group=True,price_collection=True,disable_material=True),
          "without-G":dict(retained_group=True,price_collection=True,disable_forward=True)}


def clocks():
    for n in TASKS:
        root,cfg,sensor=records(n)
        token={instruction(sensor):sensor.name("S1")}
        block=assemble([sequences(root,m,token) for m in ARM],"held-out")
        if block["disagreement"]:
            raise ValueError("Inconsistent receipt panel")
        for i,s in enumerate(block["each"],1):
            if not typed(s):
                yield n,i,None,"other-sensor"
            elif not valid_shape(s,4,cfg["per_request"]):
                yield n,i,None,"missing-"+s["status"]
            else:
                yield n,i,tuple(zip(s["duration"],s["write_s"])),"complete"


def synthetic(h,spec):
    role="blocked" if getattr(spec,"pair_sources",False) else spec.first
    signal={"box_count":1,"blocked":False,"cracked":True}[role]
    series=[dict(block="constructed-%d"%i,status="complete",field=role,n=1,
                 duration=14.,write_s=1.,outcome=[signal]) for i in range(5)]
    return dict(h,two_views=series,stage_series=[],series=[])


def instrument(schedule):
    class Timed(Camera):
        def slot(self):
            old=self.periods
            try:
                if 2<=self.calls<=5:
                    if getattr(self.dispatch_signal,"width",1)!=1:
                        raise ValueError("Only singleton primary measurements in this timing tape")
                    self.periods=schedule[self.calls-2]+old[2:]
                return super().slot()
            finally:
                self.periods=old
    return Timed


def verify(log,cam):
    record=observed(log,cam)
    if [q[0] for q in cam.asked[:4]]!=["S1","S2","S3","S4"]:
        raise ValueError("Unexpected observable order")
    decisions=[]
    for step in range(2,6):
        events=[]
        origin=cam.starts[step]
        for v in log:
            if (v.get("step")!=step or v["t"]>=cam.ends[step]
                    or v["event"] not in ("advance","advance-photo") and
                       not (v["event"]=="selection" and v.get("stage") in ("pending","after-shutter"))):
                continue
            if v["t"]<origin:
                raise ValueError("Action predates the primary request")
            events.append((v["event"],v.get("at",v.get("origin")),v.get("site",v.get("target")),
                          v.get("selected"),round(v["t"]-origin,6)))
        decisions.append(tuple(events))
    bound=[v for v in log if v["event"]=="group-material-released"]
    remote=[v for v in log if v["event"]=="consumed-material" and v.get("group_width")]
    if (len(bound)!=len(remote) or len(remote)>1 or cam.widths[:4]!=[1]*4 or
            len(cam.widths)>5 or len(cam.final_exposures)!=sum(cam.widths)):
        raise ValueError("Unexpected service shape")
    if remote:
        first,=bound
        receipt,=remote
        k=first["site"]
        primary="S"+k[1:]
        start=cam.starts[receipt["step"]]
        if (not first["captured"]<cam.returned[primary]<=first["t"]<=start
                or first["photo"]!=receipt["photo"] or first["exposure"]!=receipt["exposure"]
                or receipt["group_width"]!=cam.widths[-1] or k!=receipt["site"]
                or first["exposure"]!=cam.final_exposures[k] or (k,first["photo"]) not in cam.asked
                or any(start<cam.accepted["S"+j[1:]] for j in first["group"])
                or sum(v["key"]==k for v in cam.env.frames.values())!=1):
            raise ValueError("Unsafe, unobserved or reacquired group member")
    for call in range(2,6):
        moves=[e for e in log if e["event"]=="advance" and e["step"]==call]
        if len(moves)>1:
            if (len(moves)!=2 or not moves[0]["selected"].startswith("P") or
                    not moves[1]["selected"].startswith("G") or moves[1]["t"]>=cam.ends[call]):
                raise ValueError("Noncausal second movement")
            target=moves[1]["site"]
            if target.startswith("D") and cam.accepted["S"+target[1:]]>moves[1]["t"]:
                raise ValueError("Second leg claimed an unconfirmed follow-up")
    before=tuple((e["site"],e["selected"]) for e in log if e["event"]=="advance"
                 and e["step"]==5 and e["t"]<cam.ends[5])
    return dict(chain=int(len(before)==2),prefix=before,decisions=tuple(decisions),remote=len(remote),
                included=sum(e["group_width"] for e in remote),
                used=record["timely"],discarded=record["wasted"],evidence=record["ordered_questions"])


def one(n,mask,when,arm,bank,motion,*,constructed,inspect=None,custom=None,price="median_s",
        camera_bank=None,service=None,decision_history=None,changes=None):
    cfg=study(n)
    proposal=deepcopy(entry(n,"flexed",protocol=study))
    proposal["work"].update(on_read="each",on_follow="together")
    s=SOURCES[GROUPS.index(n)]
    h=prior(s,bank)
    if constructed:
        h=synthetic(h,controls(cfg)["inspection"])
    if decision_history:
        h.update(decision_history)
    options=dict(width_preference=True,disable_grouping=True,release_geometry=True,
                 phase_history=not constructed,panel_only=True,retain_explicit=True,
                 uniform_group_views=True,**VARIANTS[arm])
    if custom:
        options.update(custom)
    if changes:
        proposal["work"].update(changes)
    if camera_bank:
        from research.flexed_v8.scalar_history import matched
        options.update(scalar_camera=True,scalar_shapes=matched(camera_bank,options.get("min_rows",4)))
        h.update(scalar_bank=camera_bank)
    witness={}
    def check(log,cam):
        witness.update(verify(log,cam))
        selections=[e for e in log if e["event"]=="selection"]
        initial={}
        for e in selections:
            if e.get("stage")=="pending" and e.get("prefix_estimate"):
                initial.setdefault(e["step"],e)
        witness.update(unsupported=sum(e.get("why")=="unmeasured-follow-contract" for e in selections),
            unobserved=sum(bool(e.get("unobserved_risk")) for e in selections),
            joint_prefix=sum(e.get("prefix_estimate",{}).get("status")=="joint-by-layout"
                             and e["selected"].startswith("G") for e in selections),
            match_status=[v["prefix_estimate"]["status"] for v in initial.values()],
            match_blocks=[v["prefix_estimate"]["matched"] for v in initial.values()
                          if "matched" in v["prefix_estimate"]],
            witness_calls=len(selections),stopped=sum(e.get("why")=="calculation-limit" for e in selections))
        if inspect:
            inspect(log,cam)
    counter=Calendar(motion,cfg["transfer"]["scene"],price)
    model=instrument(when) if service is None else service(when)
    # The ordinary detail and entry clocks are held fixed across both
    # paths. No historical primary time is used for a different role.
    result=replay(n,mask,"ordinary","frozen-flexed",proposal,h,counter,experiment=options,
                  watch=check,clock_class=model)
    return dict(witness,elapsed=result["elapsed"],wait=result["wait"],calls=result["calls"],
                shots=result["shots"],travel=result["travel"],expired=result["expired"],
                cpu_ms=result["cpu_ms"],p=result["P"],g=result["G"],
                fallback=counter.stats["fallbacks"],sparse=counter.stats["sparse"],
                routed=counter.stats["routed"],denied=counter.stats["map_denials"])


def designs():
    for n,i,when,why in clocks():
        if when is not None:
            yield "observed-clock",n,i,when
    for n,t in product(TASKS,PROFILES):
        yield "high-trigger",n,t,((t,1.),)*4


def controls_grid():
    motion=list(archive())
    history=dict(snapshots())["before-second"]
    for tag,n,i,when in designs():
        for mask,arm in product(masks(n-7),VARIANTS):
            v=one(n,mask,when,arm,history,motion,constructed=tag=="high-trigger")
            yield dict(source=tag,group=n,clock=i,mask="".join(str(int(x)) for x in mask),arm=arm,**v)
        print("closed",tag,n,i,flush=True)


def summary(rows):
    expected={(tag,n,i,"".join(str(int(x)) for x in mask),a) for tag,n,i,_ in designs()
              for mask,a in product(masks(n-7),VARIANTS)}
    book={(r["source"],r["group"],r["clock"],r["mask"],r["arm"]):r for r in rows}
    if len(rows)!=len(book) or set(book)!=expected:
        raise ValueError("Missing matched position")
    for (tag,n,i,b,a),r in book.items():
        alt=book[tag,n,i,b[:3]+("0" if b[-1]=="1" else "1"),a]
        original=book[tag,n,i,b,"old"]
        if (r["prefix"]!=alt["prefix"] or r["calls"]!=original["calls"]
                or r["evidence"]!=original["evidence"] or r["remote"]>r["chain"]
                or (b[-1]=="0" and r["remote"])):
            raise ValueError("Changed pre-reply decision, job order or observation coverage")
    for tag in ("observed-clock","high-trigger"):
        for field,values in (("all",["all"]),("group",TASKS),("clock",PROFILES if tag=="high-trigger" else ())):
            for name,a in product(values,VARIANTS):
                keys=[k for k,r in book.items() if k[0]==tag and k[-1]==a and
                      (field=="all" or r[field]==name)]
                if not keys:
                    continue
                data=[book[k] for k in keys]
                gain=[book[k[:-1]+("old",)]["elapsed"]-book[k]["elapsed"] for k in keys]
                avg=lambda var:round(mean(v[var] for v in data),6)
                count=lambda var:sum(v[var] for v in data)
                yield dict(source=tag,scope=field,value=name,arm=a,n=len(data),
                    mean_s=avg("elapsed"),with_cost_s=round(avg("elapsed")+.001*avg("cpu_ms"),6),
                    wait_s=avg("wait"),calls=avg("calls"),travel_s=avg("travel"),shots=avg("shots"),
                    double_leg=count("chain"),adopted_group=count("remote"),adopted_any=count("used"),
                    gains_s=round(mean(gain),6),faster=sum(t>.0001 for t in gain),
                    slower=sum(t<-.0001 for t in gain),loss_s=round(max(0.,-min(gain)),6),
                    cuts=count("expired"),missing=count("fallback"),sparse=count("sparse"))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("table",type=Path)
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    print("clock support",Counter(reason for *_,reason in clocks()))
    if not args.read:
        with args.raw.open("x",encoding="utf-8") as f:
            for r in controls_grid():
                print(json.dumps(r,allow_nan=False),file=f)
    results=list(summary([json.loads(line) for line in args.raw.read_text().splitlines()]))
    save_table(args.table,results)
    for row in results:
        if row["scope"]=="all":
            print(row)
