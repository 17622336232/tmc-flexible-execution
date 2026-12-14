"""Can the same actual evidence stream support earlier movement?

Re-issue no requests. Use the exact sequence of measured poses/exposures
for the same vehicle path and the exact nonclock dialogue. A changed path,
interrupted service or changed prompt ends the comparison for that arm.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control,packet_stage
from research.flexed_v8.mobile_referee import close
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_attached_chain import Stream
from scripts.flexed_v8_sealed_flight import Recorded
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_packet_replay import replay
from scripts.flexed_v8_return_experience import enrich


class OnPath(Stream):
    def __init__(self,account,folder,motion):
        super().__init__(account,folder,motion)
        # Same-position early arrivals read inertial pose again *after*
        # the shutter. Recover that public numeric reading only, never
        # the action, contents of a reply, or the feedback decision.
        for q in account.tape:
            data=q["input"]
            station=data["geometry"]["station"]
            feedback=data.get("last_tool_feedback") or {}
            if (not station.startswith(("S","D")) or feedback.get("station")!=station
                    or set(feedback)!={"ok","station","position","yaw"}):
                continue
            img=data["current_image_id"]
            frame=read(account.check("private/robot/"+img+".json"))
            from research.flexed_v8.mobile import distance
            sensor=dict(feedback["position"],yaw=feedback["yaw"])
            if (not data["recent_actions"] or data["recent_actions"][-1]["feedback"]!=feedback
                    or frame["key"]!=station or frame["epoch"]!=self.epoch
                    or frame["sha256"]!=q["image_sha256"][-1] or not close(sensor,self.goals[station])
                    or abs(sensor["yaw"]-frame["yaw"])>.005 or distance(sensor,frame["position"])>.005):
                raise ValueError("Post-capture odometry is unsupported")
            self.after_frame[frame["exposure"]]=sensor

    def move(self,k,*,single=False,waypoint=None):
        if k!="H":
            return super().move(k,single=single,waypoint=waypoint)
        if self.account.calls!=len(self.account.tape) or self.terminal:
            raise ValueError("Unsupported return")
        home=next(t for t in self.flight if t["event"]=="move_start" and
                   (t["key"]=="H" or t["key"].startswith("home-leg-")))
        if not close(home["origin"],self.pose):
            raise ValueError("Unmatched home origin")
        while self.step<len(self.trace):
            key=self.trace[self.step]["key"]
            if key!="H" and not key.startswith("home-leg-"):
                raise ValueError("Unfinished capture at home command")
            self.consume("move_end",key)
            self.route.append(key)
        if self.route[-1]!="H" or not close(self.pose,self.goals["H"]):
            raise ValueError("Incomplete home segment")
        self.terminal=self.active="H"


def catalogue():
    for label in ("row-dev15","row-dev16","row-pressure03","row-pressure04"):
        group=BASE/label
        reg=read(group/"registration.json")
        cfg=reg["config"]
        old=Path(cfg["history"])
        if digest(old)!=reg["files"][str(old)]:
            raise ValueError("Original historical inputs not sealed")
        prior=read(old)
        if label!="row-dev15":
            prior=enrich(old)
        if any((str(group)+"/") in v for v in prior["sources"]):
            raise ValueError("Active layout present in training observations")
        for arm in cfg["order"]:
            ep=group/arm
            for position in replay(ep,prior):
                # Only the pre-receipt visit determined by recorded
                # postponement and terminal spare is matched.
                yield ep,cfg,prior,position


def try_track(ep,cfg,h,treatment,position):
    tape=Recorded(ep,cfg)
    policy=dict(cfg["policy"],packet_stage=treatment!="wait",rejoin_on_reply=True,
                renew_return_budget=treatment!="fixed-reverse")
    method=ep.name
    if method=="without-many-order":
        method="flexed"
        policy["disable_many_order"]=True
    # The only intervention is the last S-departure policy. Other roles
    # remain on their original strategy. Synchronization is not a service cost.
    settings=dict(policy=policy,motion_budget=cfg["motion_budget"])
    original=packet_stage.selection
    def applied(s,target,via,costs,opt,carry,mode,**guard):
        m="without-history" if treatment in ("first-legal","fixed-reverse") else "flexed"
        return original(s,target,via,costs,opt,carry,m,**guard)
    with TemporaryDirectory() as temp,patch.object(packet_stage,"selection",applied):
        root=Path(temp)
        flight=OnPath(tape,root/"flight",None)
        robot=control.RowRobot(flight,dict(h,leg_span=policy["leg_span"]),settings,root)
        robot.costs.update=lambda *a,**kw:None
        entry=dict(treatment=treatment,complete=False)
        try:
            report,stats=control.run(robot,cfg["instruction"],root,lambda *a,**k:None,cfg["deadline"],
                  model=tape,trace=Timeline(root/"timeline.jsonl"),method=method,settings=settings,started=monotonic())
            g=read(tape.check("grade.json"))
            previous=read(tape.check("result.json"))["report"]
            if (not g["strict"] or report!=previous or len(report["records"])!=g["required"]
                    or tape.calls!=len(tape.tape) or tape.calls!=stats["calls"] or robot.ledger.outstanding
                    or robot.ledger.violations or robot.ledger.conflict or flight.active!="H"
                    or not robot.ledger.permits("H") or flight.step!=len(flight.trace)):
                raise ValueError("No identical evidence and report")
            for item in report["records"]:
                name=item["evidence_image_id"]
                archived=read(tape.check("private/robot/"+name+".json"))
                block=read(root/(name+".json"))
                if (block["exposure"]!=archived["exposure"] or block["key"]!=archived["key"] or
                       digest(root/(name+".jpg"))!=digest(tape.check("private/robot/"+name+".jpg"))):
                    raise ValueError("Changed report exposure")
            entry.update(complete=True,records=len(report["records"]),
                report=sha256(json.dumps(report,sort_keys=True).encode()).hexdigest())
        except (ValueError,RuntimeError) as error:
            entry.update(error=str(error)[:180])
        log=lines(root/"scheduler.jsonl")
        transitions=[v for v in log if v["event"].startswith("packet-stage-")]
        entry.update(calls=tape.calls,positions=tape.reached,observations=len(flight.frames),consumed_events=flight.step,route=flight.route,
            mechanism=[v["event"] for v in transitions],
            refreshed=[dict(at=v["at"],step=v["step"],chosen=v["selected"],review=v["renewal"],proof=v["proof"])
                        for v in log if v["event"]=="selection" and "renewal"in v])
        for held in entry["refreshed"]:
            if held["chosen"]=="wait":
                continue
            s=held["step"]
            issue=tape.tape[s-1]["dispatched_monotonic_seconds"]
            paid=0.
            start=None
            for v in flight.flight:
                if v["t"]>issue:
                    break
                if v["event"]=="move_start":
                    start=v["t"]
                if v["event"]=="move_end":
                    paid+=v["t"]-start
                    start=None
            margin=dict(seconds=flight.flight[0]["until"]-issue-policy["compute_ms"]/1000.,
                        motion=cfg["motion_budget"]-paid,sends=cfg["per_arm"]-s)
            if (start or not held["review"]["ok"] or held["proof"]["seconds"]>=margin["seconds"]
                    or held["proof"]["motion"]>=margin["motion"] or held["proof"]["sends"]>margin["sends"]):
                raise ValueError("Renewal did not fit original dispatch")
            held["old_availability"]=margin
        start=next((v for v in transitions if v["event"]=="packet-stage-start"),None)
        choice=next((v for v in transitions if v["event"]=="packet-stage-choice"),None)
        if choice:
            entry.update(choice=choice["selected"],why=choice["why"],compute_ms=1000*choice["compute_s"])
        if start:
            paid=choice["proof"]
            if (not paid["ok"] or start["target"]!=position["target"] or start["via"]!=position["via"]
                    or start["step"]!=position["index"] or paid["seconds"]>=position["left"]
                    or paid["motion"]>=position["budget"] or paid["sends"]>position["slots"]):
                raise ValueError("Faster replay admitted a previously unfunded intervention")
            if entry["complete"]:
                accepted=next(v for v in log if v["event"]=="receipt" and v["call"]==start["step"])
                terminal=next(v for v in transitions if v["event"]=="packet-stage-continued")
                move=next(v for v in flight.flight if v["event"]=="move_start" and v["key"]=="via-"+start["via"])
                linked=next(v for v in flight.flight if v["event"]=="move_end" and v["key"]==move["key"]
                            and v["t"]>move["t"])
                due=accepted["remaining"]
                if (not start["t"]<accepted["t"]<=terminal["t"] or start["target"] not in due
                         or any(k not in g["evidence"] or g["evidence"][k]["call"]<=start["step"] for k in due)
                         or g["evidence"][start["target"]]["camera"]<linked["t"]
                         or move["t"]<tape.tape[start["step"]-1]["return_monotonic_seconds"]):
                    raise ValueError("Approach not tied to the returned decision and final evidence")
                entry.update(due=due,used=terminal["sources"],period=linked["t"]-move["t"])
        return entry


def run():
    result=[]
    for ep,cfg,h,point in catalogue():
        q=lines(ep/"private/robot/model_calls.jsonl")[point["index"]-1]
        row=dict(layout=ep.parent.name,arm=ep.name,posted=point["target"],reply=point["post_answer"],
                 remaining_wait=point["remaining_wait"],archive=digest(ep/"digests.json"),
                 qualified=len(h.get("return_instructions",[])))
        result.append(row)
        if q.get("error"):
            row.update(interrupted=q["error"]["code"],retained=True)
            continue
        trials=[try_track(ep,cfg,h,mode,point) for mode in ("wait","price","fixed-reverse","first-legal")]
        row["treatments"]=trials
        if all(t["complete"] for t in (trials[0],trials[1],trials[-1])):
            trials=[t for t in trials if t['complete']]
            if len({t["report"] for t in trials})!=1 or any(
                    t["route"]!=trials[0]["route"] for t in trials[1:]):
                raise ValueError("Different outcome on an apparently aligned continuation")
            if trials[-1].get("period"):
                fee=cfg["policy"]["compute_ms"]/1000.
                row.update(conditional_shift_s=min(trials[-1]["period"],
                            max(0.,point["remaining_wait"]-fee))-fee)
    return dict(scope="Original prompts and observations on their exact recorded routes. Non-clock fields "
                "must match before reuse. Binding is tested with short synchronization delays and frozen "
                "historical prices. Conditional shift is only a sensitivity on unchanged physical actions and "
                "service clocks. No online success or current-layout learning.",
                rows=result,program=digest(Path(__file__)))


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():
        ap.error("Fresh output required")
    out=run()
    write(args.out,out)
    for item in out["rows"]:
        print(item["layout"],item["arm"],[(v["treatment"],v.get("error",v.get("choice")))
            for v in item.get("treatments",())],item.get("interrupted"),item.get("conditional_shift_s"))
