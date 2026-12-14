"""Six sealed replies through the original loop with and without a duplicate.

Replay only non-clock-identical requests. Return is a separate motion
measurement, never a new end-to-end experiment or a source of observations.
Both arms get the very same final explicit request and answer. No fallback
to a live model, no image outside the sealed controller's epoch.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.arrival import via_observed
from research.flexed_v8.mobile import distance
from research.flexed_v8.mobile_referee import close
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_sealed_flight import Recorded,Cameras
from scripts.flexed_v8_attached_photos import ROOT,CAL,assess,metered
from scripts.flexed_v8_pending_motion import summary
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE


class Stream(Cameras):
    def __init__(self,account,folder,motion):
        super().__init__(account,folder)
        self.via=[]
        self.measurement=motion
        self.terminal=None
        self.views={}
        self.after_frame={}
        self.prefix=[]
        for q in account.tape:
            name=q["input"]["current_image_id"]
            meta=read(account.check("private/robot/"+name+".json"))
            self.views[meta["exposure"]]=q["input"]["geometry"]
            actions=q["input"]["recent_actions"]
            observation=actions[-1]["feedback"] if actions else None
            # Normal GPT feedback during a multi-photo forward step includes
            # a *second* public odometry sample after the shutter. Only replay
            # this numeric sensor channel, never the action or feedback text.
            if (observation and observation.get("station")==meta["key"]
                    and q["input"].get("pending_surveys")):
                pose={**observation["position"],"yaw":observation["yaw"]}
                if (not close(pose,self.goals[meta["key"]]) or
                    distance(pose,meta["position"])>.005 or abs(pose["yaw"]-meta["yaw"])>.005):
                    raise ValueError("Unmatched post-shutter odometry")
                self.after_frame[meta["exposure"]]=pose

    def check_goal(self,goal):
        if self.active!="H" and distance(self.goals[self.active],goal)>4.5:
            err=ValueError("Public range surrogate")
            err.code="goal_unobserved"
            err.evidence={"map_query_reason":"not_known_free"}
            raise err

    def move(self,k,*,single=False,waypoint=None):
        if self.terminal:
            raise RuntimeError("No observations after a motion calibration")
        if k=="H":
            if self.account.calls!=len(self.account.tape):
                raise ValueError("Unobserved return")
            # Consume only a measured terminal return starting at this place
            # after this exact sequence of service poses.
            eligible=[]
            for key in ("hold","repeat"):
                name="repeat-isolated" if key=="repeat" and (CAL.parent/"isolation.json").exists() else key
                log=CAL.parent/name/"private/robot/flight.jsonl"
                if digest(log)!=self.measurement["rows"][key]["source"]:
                    raise ValueError("Altered motion source")
                events=lines(log)
                visited=[x["key"] for x in events if x["event"]=="move_end" and x["key"][0] in "SD"]
                if self.prefix!=visited:
                    continue
                last=next(v for v in reversed(events) if v["event"]=="move_end")
                start=next(v for v in events if v["event"]=="move_start" and
                           (v["key"]=="H" or v["key"].startswith("home-leg-")))
                if (visited[-1]!=self.active or last["key"]!="H" or
                        not close(start["origin"],self.goals[self.active]) or not close(last["actual"],self.goals["H"])):
                    raise ValueError("Movement calibration not aligned")
                eligible.append((key,start,last))
            (self.terminal,a,b),=eligible
            self.motion+=b["t"]-a["t"]
            self.active="H"
            self.pose=b["actual"]
            self.route.append("H")
            return
        def execute(name,point):
            self.check_goal(point)
            e=self.consume("move_end",name)
            if not close(e["actual"],point):
                raise ValueError("Unreached directed leg")
            self.active=name[4:] if name.startswith("via-") else name
            self.route.append(name)
            start=next(v for v in reversed(self.flight) if v["event"]=="move_start" and v["t"]<e["t"])
            if start["key"]!=name:
                raise ValueError("Incorrect motion accounting")
            self.motion+=e["t"]-start["t"]
            return e["actual"]
        if waypoint is not None:
            if waypoint!=self.visited.get(k):
                raise ValueError("Unsupported local waypoint")
            execute("via-"+k,waypoint)
            return
        if not single:
            via_observed(self.pose,self.goals[k],self.visited,self.check_goal,execute,lambda *a,**kw:None)
        endpoint=execute(k,self.goals[k])
        self.prefix.append(k)
        if k.startswith("S"):
            self.visited[k]=endpoint

    def photograph(self):
        if self.terminal:
            raise ValueError("A separate motion trial cannot supply an image")
        e=self.consume("camera_end",self.active)
        name=e["name"]
        src="private/flight/"+name
        photo=read(self.account.check(src+".json"))
        jpg=self.account.check(src+".jpg")
        if (photo["sha256"]!=digest(jpg) or photo["sha256"]!=e["sha256"] or photo["epoch"]!=self.epoch
                or photo["key"]!=self.active or photo["ros_stamp"]<=photo["after"]
                or not close(photo,self.goals[self.active])):
            raise ValueError("Unsupported exposure")
        at=monotonic()
        (self.root/(name+".jpg")).write_bytes(jpg.read_bytes())
        self.frames[name]=dict(photo,camera_begin=at,received=monotonic())
        self.geometry[name]=self.views.get(name,self.snapshot())
        if name in self.after_frame:
            self.pose=self.after_frame[name]
        return name


def exercise(reg,account,measured,*,bound,hold):
    group,call=account
    entry=reg["inputs"][group]
    p=BASE/group
    ep=p/entry["arm"]
    cfg=read(p/"registration.json")["config"]
    if ep.name!="without-many-order" or entry["receipts"]!=digest(ep/"digests.json"):
        raise ValueError("Different control prefix")
    tape=Recorded(ep,cfg)
    if tape.tape[-1]["logical_job_attempt"]!=entry["step"]:
        raise ValueError("Different terminal request")
    if bound:
        tape.tape[-1]=call
    if digest(Path(cfg["history"]))!=entry["prior"]:
        raise ValueError("Pricing inputs changed")
    h=dict(read(cfg["history"]),leg_span=cfg["policy"]["leg_span"])
    options=dict(policy=dict(cfg["policy"],disable_many_order=True,bind_attached_pair=bound,
                             price_attached_pair=hold),motion_budget=cfg["motion_budget"])
    with TemporaryDirectory() as temp:
        root=Path(temp)
        f=Stream(tape,root/"flight",measured)
        robot=control.RowRobot(f,h,options,root)
        # Local nanosecond actions and request synchronization durations are
        # not empirical feedback. Freeze the prior for the decision probe.
        robot.costs.update=lambda *a,**kw:None
        report,stats=control.run(robot,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],
             model=tape,trace=Timeline(root/"timeline.jsonl"),method="flexed",settings=options,started=monotonic())
        old=read(tape.check("result.json"))["report"]
        g=read(tape.check("grade.json"))
        def encode(r,ordered=True):
            # The task requires a full set of rows without a mandated
            # presentation order. Preserve every key and duplicate count.
            x=r if ordered else dict(r,records=sorted(r["records"],key=lambda row:json.dumps(row,sort_keys=True)))
            return json.dumps(x,sort_keys=True,ensure_ascii=False).encode()
        if (not f.terminal or f.active!="H" or not g["strict"] or stats["calls"]!=len(tape.tape)
                or tape.calls!=len(tape.tape) or (report!=old if not bound else encode(report,False)!=encode(old,False))
                or robot.ledger.outstanding
                or robot.ledger.conflict or robot.ledger.violations or not robot.ledger.permits("H")
                or len(report["records"])!=g["required"]):
            raise ValueError("Not an unchanged complete report")
        for row in report["records"]:
            pic=row["evidence_image_id"]
            stem=root/(pic+".jpg")
            meta=read(root/(pic+".json"))
            if (digest(stem)!=digest(tape.check("private/robot/"+pic+".jpg"))
                    or read(tape.check("private/robot/"+pic+".json"))["exposure"]!=meta["exposure"]):
                raise ValueError("Unsupported final picture")
        log=lines(root/"scheduler.jsonl")
        i=entry["step"]
        last,=[v for v in log if v["event"]=="selection" and v["step"]==i]
        check=next((e for e in log if e["event"]=="attached-scan" and e["step"]==i),None)
        entrypoint=lines(tape.check("private/robot/model_calls.jsonl"))[-1]["dispatched_monotonic_seconds"]
        left=f.flight[0]["until"]-entrypoint
        spent=[r for r in f.flight if r["event"] in ("move_start","move_end") and r["t"]<=entrypoint]
        paid=sum(z["t"]-a["t"] for a,z in zip(spent[::2],spent[1::2]))
        if bound:
            if (not check or check["why"]!="bound" or check["pair"]!=call["input"]["pending_details"]
                    or check["proof"]["seconds"]>=left or check["proof"]["motion"]>=cfg["motion_budget"]-paid
                    or check["proof"]["sends"]>cfg["per_arm"]-i+1):
                raise ValueError("Price test did not fit original budget")
        return dict(binding=bound,price=hold,stops=f.route,fields=len(report["records"]),
            exposures=len(f.frames),calls=tape.calls,requests=tape.reached,
            issued=digest(ep/"digests.json"),sensor_updates=len(f.after_frame),
            terminal=f.terminal,chosen=last["selected"],reason=last["why"],
            price_at_wait=last.get("attached",{}).get("price"),decision_ms=1000*last["compute_s"],
            binding_ms=1000*check["compute_s"] if check else None,remaining=left,
            returned_report=sha256(encode(report)).hexdigest(),same_as_historical_order=report==old,
            verified_photos=len(report["records"]))


def run():
    reg=read(ROOT/"registration.json")
    (account,)=metered(reg,ROOT)
    if read(ROOT/"summary.json")!=assess(reg) or not assess(reg)["same_continuation"]:
        raise ValueError("No equivalent terminal response")
    # Verify against the sealed motion study, not a later revision of the flight runner.
    revised=CAL.parent/"isolation.json"
    motion=read(revised)["revised"] if revised.is_file() else read(CAL.parent/"registration.json")
    measured=summary(motion)
    if read(CAL)!=measured:
        raise ValueError("Changed motion observations")
    rows=[exercise(reg,account,measured,bound=b,hold=d) for b,d in ((False,False),(True,False),(True,True))]
    old,read_pair,wait=rows
    if (old["stops"]!=read_pair["stops"] or old["terminal"]!="repeat" or wait["terminal"]!="hold"
            or read_pair["returned_report"]!=wait["returned_report"]
            or read_pair["stops"][:-2]!=wait["stops"][:-1] or any(
                q["calls"]!=old["calls"] or
                q["requests"]!=old["requests"] for q in rows) or read_pair["exposures"]!=wait["exposures"]+1):
        raise ValueError("A different change interrupted the comparison")
    return dict(rows=rows,trigger=reg["counts"],timer_difference=measured["gain_given_complete"],
        fixed_model_seal=read(ROOT/"summary.json")["seal"],program=digest(Path(__file__)),
        scope="Local replay on the same nonclock inputs. Historical images and results only. "
              "The last home motion is a separate timer experiment. No online success or speed assigned.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    try:
        result=run()
    except Exception as error:
        write(a.out,dict(error=type(error).__name__,detail=str(error)[:250],source=digest(Path(__file__))))
        raise
    write(a.out,result)
    for x in result["rows"]:
        print(x["binding"],x["price"],x["fields"],x["calls"],x["exposures"],x["stops"],x["reason"])
