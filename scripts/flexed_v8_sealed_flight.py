"""Replay a sealed fixed-policy trace with and without a pending-ID move.

Original actions and photos are consumed in order. No event or image is
generated beyond the original observation stream. Request handling is local
and cannot fall through to an online client. Service duration is only used
in the *post hoc* time calculation after all physical and logical checks.
"""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_pressure_flights import pairs,records,BASE


def same_request(prompt,data,images,old):
    """Return non-clock differences only. Reject before supplying any reply."""
    if (sha256(prompt.encode()).hexdigest()!=old["instructions_sha256"]
            or [sha256(b["data"]).hexdigest() for b in images]!=old["image_sha256"]
            or old.get("error") or not old.get("output")):
        raise ValueError("Different prompt, attachment or unsupported sealed output")
    return sorted(k for k in set(data)|set(old["input"]) if k!="execution_clock"
                  and (k not in data or k not in old["input"] or json.dumps(data.get(k),sort_keys=True,ensure_ascii=False)!=
                      json.dumps(old["input"].get(k),sort_keys=True,ensure_ascii=False)))


class Recorded:
    def __init__(self,ep,cfg):
        self.ep=ep
        self.seals=read(ep/"digests.json")
        self.cfg=cfg
        self.calls=0
        self.dispatch_signal=None
        self.wall_seconds=0.
        self.request_budget=SimpleNamespace(limit=cfg["per_arm"])
        self.tape=lines(self.check("private/robot/model_calls.jsonl"))
        self.reached=[]

    def check(self,file):
        path=self.ep/file
        if digest(path)!=self.seals[file]:
            raise ValueError("Changed input")
        return path

    def request(self,prompt,data,images):
        if self.calls>=min(self.request_budget.limit,len(self.tape)):
            raise ValueError("Unsupported extra request")
        answer=self.tape[self.calls]
        diff=same_request(prompt,data,images,answer)
        if diff:
            raise ValueError("Changed request %s %s"%(self.calls+1,diff))
        self.calls+=1
        self.reached.append(data["geometry"]["station"])
        if self.dispatch_signal:
            self.dispatch_signal.set()
            # Synchronization only. Neither this sleep nor thread execution
            # time is interpreted as a service, motion or shutter duration.
            sleep(.075)
        return deepcopy(answer["output"])


class Cameras:
    def __init__(self,account,folder):
        self.account=account
        self.root=folder
        folder.mkdir()
        self.flight=lines(account.check("private/flight/flight.jsonl"))
        self.trace=[v for v in self.flight if v["event"] in ("move_end","camera_end")]
        self.step=0
        self.goals=self.flight[0]["goals"]
        self.epoch=self.flight[0]["epoch"]
        self.active="H"
        self.pose=self.goals["H"]
        self.motion=0.
        self.until=monotonic()+account.cfg["deadline"]
        self.frames={}
        self.geometry={}
        self.visited={}
        self.route=[]
        self.platform=SimpleNamespace(adapter=self,evidence_scene_epoch=lambda:self.epoch,
                                      check_goal=self.check_goal)

    def check_goal(self,goal):
        # This replay only supports already demonstrated direct legs. Never
        # use the next recorded waypoint to select the controller's goal.
        if goal not in self.goals.values():
            raise ValueError("Non-station target")

    def snapshot(self):
        return dict(position={k:self.pose[k] for k in "xyz"},yaw=self.pose["yaw"])

    def consume(self,kind,key):
        if self.step>=len(self.trace):
            raise ValueError("Out of observations")
        event=self.trace[self.step]
        if (event["event"],event["key"])!=(kind,key):
            raise ValueError("Off support at %d, need %s %s"%(self.step,kind,key))
        self.step+=1
        self.pose=event["actual"]
        return event

    def move(self,k,*,single=False):
        event=self.consume("move_end",k)
        self.active=k
        self.route.append(k)
        start=next(v for v in reversed(self.flight) if v["event"]=="move_start" and v["t"]<event["t"])
        if start["key"]!=k:
            raise ValueError("Not a single registered leg")
        self.motion+=event["t"]-start["t"]
        if self.step<len(self.trace) and self.trace[self.step]["event"]=="camera_end":
            if self.trace[self.step]["key"]!=k:
                raise ValueError("Unmatched camera placement")

    def photograph(self):
        e=self.consume("camera_end",self.active)
        name=e["name"]
        source="private/flight/"+name
        meta=read(self.account.check(source+".json"))
        jpg=self.account.check(source+".jpg")
        if (meta["sha256"]!=digest(jpg) or meta["sha256"]!=e["sha256"]
                or meta["key"]!=self.active or meta["epoch"]!=self.epoch
                or meta["ros_stamp"]<=meta["after"] or meta["camera_begin"]>meta["received"]):
            raise ValueError("Bad exposure")
        # Map the two monotonic receipt markers into the local replay session.
        # ROS times, pose, hashes and order stay the original ones.
        begin=monotonic()
        (self.root/(name+".jpg")).write_bytes(jpg.read_bytes())
        self.frames[name]=dict(meta,camera_begin=begin,received=monotonic())
        current=self.account.tape[self.account.calls]["input"]["geometry"]
        # A deferred first photo is not shown as current in a paired request.
        # Its only required geometry is the measured, original camera pose.
        self.geometry[name]=current if current["station"]==self.active else self.snapshot()
        return name


def verify_episode(ep,cfg,enabled):
    tape=Recorded(ep,cfg)
    initial=Path(cfg["history"])
    if digest(initial)!=read(ep.parent/"registration.json")["files"][str(initial)]:
        raise ValueError("Different prior")
    history=dict(read(initial),leg_span=cfg["policy"]["leg_span"])
    options=dict(policy=dict(cfg["policy"],pair_motion=enabled),motion_budget=cfg["motion_budget"])
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        flight=Cameras(tape,root/"cameras")
        robot=control.RowRobot(flight,history,options,root)
        robot.costs.update=lambda *a,**k:None
        report,stats=control.run(robot,cfg["instruction"],root,lambda *a,**k:None,cfg["deadline"],
                         model=tape,trace=Timeline(root/"timeline.jsonl"),method="without-history",
                         settings=options,started=monotonic())
        journal=lines(root/"scheduler.jsonl")
        if (flight.active!="H" or flight.step!=len(flight.trace) or tape.calls!=len(tape.tape)
                or stats["calls"]!=tape.calls or robot.ledger.conflict or robot.ledger.violations
                or robot.ledger.outstanding or not read(ep/"grade.json")["strict"]
                or report!=read(tape.check("result.json"))["report"]):
            raise ValueError("Different outcome")
        reached=[e for e in journal if e["event"]=="id-leg-continued"]
        receipts=[e for e in journal if e["event"]=="receipt"]
        matched=[]
        for event in reached:
            k=event["step"]
            trigger,=[e for e in journal if e["event"]=="id-leg-start" and e["step"]==k]
            decision,=[e for e in journal if e["event"]=="id-leg-choice" and e["step"]==k]
            before,after=receipts[k-2:k]
            goal=event["target"]
            if (not decision["proof"]["ok"] or before["t"]>trigger["t"] or after["t"]<trigger["t"]
                    or set(after["accepted"])!={event["origin"],event["first"]}
                    or goal not in before["remaining"] or goal not in after["remaining"]
                    or not any(goal in r["accepted"] for r in receipts[k:])
                    or event["via"]!=goal):
                raise ValueError("Unconfirmed shifted leg")
            dispatch=tape.tape[k-1]["dispatched_monotonic_seconds"]
            remaining=flight.flight[0]["until"]-dispatch
            ends=[v for v in flight.flight if v["event"]=="move_end" and v["t"]<=dispatch]
            beginnings=[v for v in flight.flight if v["event"]=="move_start" and v["t"]<=dispatch]
            motion=sum(a["t"]-b["t"] for a,b in zip(ends,beginnings))
            margin=cfg["policy"]["compute_ms"]/1000.
            if (len(ends)!=len(beginnings) or decision["proof"]["seconds"]+margin>=remaining
                    or decision["proof"]["sends"]>cfg["per_arm"]-k
                    or decision["proof"]["motion"]+motion+margin>=cfg["motion_budget"]
                    or decision["compute_s"]>margin):
                raise ValueError("Unfunded at the original dispatch clock")
            matched.append(dict(step=k,goal=goal,from_site=event["origin"],
                                original_seconds=remaining,original_motion_left=cfg["motion_budget"]-motion,
                                compute_s=decision["compute_s"],proof=decision["proof"]))
        return dict(records=len(report["records"]),calls=tape.calls,images=len(flight.frames),
                    route=flight.route,questions=tape.reached,shifts=matched)


def cost(legs,calls,flight,elapsed,allowance):
    """Charge a full per-decision allowance, even if the transfer has slack."""
    saved=0.
    rows=[]
    for v in legs:
        call=calls[v["step"]-1]
        wait=call["return_monotonic_seconds"]-call["dispatched_monotonic_seconds"]
        first=next(e for e in flight if e["event"]=="move_start" and e["t"]>call["return_monotonic_seconds"])
        end=next(e for e in flight if e["event"]=="move_end" and e["t"]>first["t"])
        leg=end["t"]-first["t"]
        if (first["key"]!=end["key"] or first["key"]!=v["goal"]
                or not all(isfinite(t) and t>0 for t in [leg,wait])
                or any(first["t"]<e["t"]<end["t"] and e["event"].startswith("camera") for e in flight)):
            raise ValueError("Not a flight-only interval")
        delta=min(wait,leg)-allowance
        saved+=delta
        rows.append(dict(call=v["step"],wait_s=wait,flight_s=leg,credit_s=delta))
    return dict(elapsed_s=elapsed,allowance_per_shift=allowance,legs=rows,saved_s=saved,
                fraction=saved/elapsed,counterfactual_s=elapsed-saved)


def exercise(group):
    item,=records([group])
    ep,cfg=item
    if ep.name!="without-history" or not pairs(ep,cfg):
        raise ValueError("Expected a sealed fixed-policy trace")
    old=verify_episode(ep,cfg,False)
    new=verify_episode(ep,cfg,True)
    if old["shifts"] or any(old[k]!=new[k] for k in old if k!="shifts"):
        raise ValueError("Not a matched comparison")
    clock=cost(new["shifts"],lines(ep/"private/robot/model_calls.jsonl"),
              lines(ep/"private/flight/flight.jsonl"),read(ep/"grade.json")["elapsed_s"],
              cfg["policy"]["compute_ms"]/1000.)
    return dict(source=digest(ep/"digests.json"),first=old,second=new,time=clock,
        scope="Sealed observations, identical nonclock requests and reports. Local execution. No new mission or model response. Assumes the same authorized directed legs, service durations, control messages and static camera exposures when retimed.")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("group")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        p.error("Existing evidence")
    answer=exercise(args.group)
    write(args.out,dict(answer,script=digest(Path(__file__))))
    print(answer["time"])
