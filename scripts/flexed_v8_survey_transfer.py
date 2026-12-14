"""Validate a public movement prefix without a fresh service request.

The observable camera series, model questions and recorded motions must
still match. No permission, map clearance, elapsed time or reading is
taken from a future step. A 4.5 m local reach test is a stated replay
assumption. A conflicting motion invalidates the comparison.
"""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from math import dist

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.arrival import via_observed
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit
from scripts.flexed_v8_sealed_flight import Cameras,Recorded



class ShortLegs(Cameras):
    def __init__(self,tape,folder,span):
        super().__init__(tape,folder)
        self.reach=span

    def check_goal(self,goal):
        # Known observation poses only. No target facts or future waypoints.
        if dist([self.pose[k] for k in "xyz"],[goal[k] for k in "xyz"])>self.reach:
            exc=ValueError("Outside replay range")
            exc.code="goal_unobserved"
            exc.evidence={"map_query_reason":"not_known_free"}
            raise exc

    def leg(self,k,goal):
        self.check_goal(goal)
        super().move(k,single=True)
        return self.pose

    def move(self,k,*,single=False,waypoint=None):
        before=self.motion
        if k=="H":
            while self.step<len(self.trace) and self.trace[self.step]["key"].startswith("home-leg-"):
                super().move(self.trace[self.step]["key"],single=True)
        elif waypoint is not None:
            if not single or self.visited.get(k)!=waypoint:
                raise ValueError("Unobserved transfer")
            self.leg("via-"+k,waypoint)
            self.active=k
            self.leg_duration=self.motion-before
            return
        elif not single:
            via_observed(self.pose,self.goals[k],self.visited,self.check_goal,self.leg,lambda *a,**k:None)
        if k!="H":
            self.check_goal(self.goals[k])
        super().move(k,single=single)
        self.leg_duration=self.motion-before
        if k.startswith("S"):
            self.visited[k]=self.pose

    def photograph(self):
        try:
            name=super().photograph()
        except ValueError:
            events=lines(self.root.parent/"scheduler.jsonl")
            print("off-support",self.account.ep.parent.name,self.account.calls,
                  [(v["event"],v.get("why"),v.get("site")) for v in events[-6:]])
            raise
        m=read(self.account.check("private/flight/"+name+".json"))
        self.latest_shot=m["received"]-m["camera_begin"]
        return name


class Feedback(control.RowRobot):
    """Record costs only when the matching completed event has been consumed."""
    def bind(self,tape):
        super().bind(tape)
        request=tape.request
        def observed(prompt,data,images):
            before=len(self.costs.feedback)
            result=request(prompt,data,images)
            if len(self.costs.feedback)>before:
                k,_=self.costs.feedback[-1]
                row=tape.tape[tape.calls-1]
                self.costs.feedback[-1]=(k,row["return_monotonic_seconds"]-row["dispatched_monotonic_seconds"])
            return result
        tape.request=observed


def restore_boundary(ep,cfg,rows,enabled,root,tape,flight):
    """Restore immediately before dispatch. Never consult later judgments."""
    from experiments.task_attack.model import observation_attachment
    journal=lines(tape.check("private/robot/scheduler.jsonl"))
    receipts={v["call"]:v for v in journal if v["event"]=="receipt"}
    chosen=None
    for j,job in enumerate(tape.tape,1):
        previous=receipts.get(j-1,{})
        todo=previous.get("remaining",[])
        open_front=[v for v in todo if v.startswith("S")]
        debt=[v for v in todo if v.startswith("D")]
        payload=job["input"]
        if (len(open_front)==1 and debt and previous.get("offer") and not payload.get("pending_surveys")
                and payload["geometry"]["station"]==open_front[0]
                and min(abs(int(k[1:])-int(open_front[0][1:])) for k in debt)*2>cfg["policy"]["leg_span"]):
            chosen=j
            break
    if chosen is None:
        raise ValueError("Missing last unpriced survey")
    index=chosen-1
    current=tape.tape[index]
    sent=current["dispatched_monotonic_seconds"]
    data=current["input"]
    initial=Path(cfg["history"])
    if digest(initial)!=read(ep.parent/"registration.json")["files"][str(initial)]:
        raise ValueError("Changed prior")
    opt=dict(cfg["policy"],survey_transit=enabled)
    prior=dict(read(initial),leg_span=opt["leg_span"],final_survey_returns=rows)
    controls=dict(policy=opt,motion_budget=cfg["motion_budget"])
    r=Feedback(flight,prior,controls,root)
    r.execution_deadline_monotonic=monotonic()+flight.flight[0]["until"]-sent
    for e in flight.flight:
        if e["t"]>=sent:
            break
        if e["event"]=="move_start":
            start=e["t"]
        if e["event"]=="move_end":
            flight.motion+=e["t"]-start
            if not e["key"].startswith("via-"):
                r.costs.update(flight.active,e["key"],e["t"]-start)
                flight.active=e["key"]
            if flight.active.startswith("S"):
                flight.visited[flight.active]=e["actual"]
        if e["event"] in ("camera_end","move_end"):
            flight.step+=1
            flight.pose=e["actual"]
        if e["event"]=="camera_end":
            m=read(tape.check("private/flight/"+e["name"]+".json"))
            if (m["received"]>=sent or m["epoch"]!=flight.epoch
                    or digest(tape.check("private/flight/"+e["name"]+".jpg"))!=m["sha256"]):
                raise ValueError("Premature exposure")
            flight.frames[e["name"]]=m
            r.costs.update(flight.active,flight.active,0.,photo=m["received"]-m["camera_begin"])
    if flight.active!=data["geometry"]["station"] or not r.fresh():
        raise ValueError("Stale last front")
    def attach(question):
        names=control.shown_ids(question["input"])
        images=[]
        sources={}
        if len(names)!=len(question["image_sha256"]):
            raise ValueError("Arity")
        for k,expected in zip(names,question["image_sha256"]):
            f="private/robot/"+k
            frame=tape.check(f+".jpg")
            details=tape.check(f+".json")
            meta=read(details)
            body=frame.read_bytes()
            original=flight.frames[meta["exposure"]]
            if (digest(frame)!=expected or meta["sha256"]!=expected or original["sha256"]!=expected
                   or meta["key"]!=original["key"] or original["received"]>question["dispatched_monotonic_seconds"]):
                raise ValueError("Unconfirmed source at decision")
            (root/(k+".json")).write_bytes(details.read_bytes())
            (root/(k+".jpg")).write_bytes(body)
            sources[k]=original
            images.append(observation_attachment(k,body,current=(k==names[-1])))
        return images,sources
    for i,past in enumerate(tape.tape[:index],1):
        pictures,sources=attach(past)
        received=receipts[i]["t"]
        if received>=sent:
            raise ValueError("Premature decision input")
        actual=r.ledger.accept(past["output"],sources,received)
        r.intent=r.intent.update(r.ledger.sites,past["output"],r.ledger.facts,r.ledger.conflict)
        r.ledger.offer=r.intent.order
        if set(actual)!=set(receipts[i]["accepted"]) or list(r.intent.order)!=receipts[i]["offer"]:
            raise ValueError("Earlier reply and work mismatch")
        if receipts[i].get("feedback_s") is not None:
            r.costs.feedback.append((past["input"]["geometry"]["station"],receipts[i]["feedback_s"]))
    shots,_=attach(current)
    if (r.ledger.conflict or r.ledger.violations
            or set(receipts[index]["remaining"])!={v.name for v in r.ledger.outstanding}):
        raise ValueError("Different outstanding work")
    tape.calls=index
    r.bind(tape)
    loop=control.Loop(r,root,"flexed",controls)
    # Reconstruct the actual historical prompt only for its two sealed
    # source revisions. same_request still verifies the full logged hash.
    version=read(ep.parent/"registration.json")["files"]["research/flexed_v8/mobile_execution.py"]
    if version in ("0db2b72768a151e64ff261e4bcb1b4b2d5a82fff997fbdff6d6f03a47553c3c0",
                   "76b88943b6e18d9b988e76cf5ab586bb4ebe9288dfc75abc9b1d44db03df47e1"):
        loop.system=loop.system.replace("无论判读一个或两个正面，先前明确给出的",
                                        "同次判读两个正面时，先前明确给出的")
    loop.model=tape
    loop.step=index
    def execute(action):
        return dict(r.move(action["goal"]),ok=True)
    reply,fb=loop.decide(tape,data,shots,execute=execute,trace=Timeline(root/"timeline.jsonl"),
              step=chosen,image_sha256=current["image_sha256"][-1])
    if not fb and reply.get("action",{}).get("type")=="move":
        execute(reply["action"])
    if tape.calls!=chosen or r.ledger.violations or r.ledger.conflict:
        raise ValueError("Inconsistent settlement")
    # The next native decision may only begin with the same actual camera.
    name=flight.photograph()
    next_input=tape.tape[chosen]
    if (flight.frames[name]["sha256"]!=next_input["image_sha256"][-1]
            or next_input["input"]["geometry"]["station"]!=r.active()
            or set(receipts[chosen]["accepted"])-set(r.ledger.facts)):
        raise ValueError("Unsupported next observation or changed obligations")
    return chosen


def exercise(ep,cfg,rows,enabled):
    tape=Recorded(ep,cfg)
    opt=cfg["policy"]
    with TemporaryDirectory() as td:
        root=Path(td)
        flight=ShortLegs(tape,root/"raw",opt["leg_span"])
        chosen=restore_boundary(ep,cfg,rows,enabled,root,tape,flight)
        journal=lines(root/"scheduler.jsonl")
        actual=read(tape.check("result.json"))
        gate=[v for v in journal if v["event"]=="survey-transfer-choice"]
        success=[v for v in journal if v["event"]=="survey-transfer-continued"]
        if len(gate)>1 or len(success)>1:
            raise ValueError("Expected one late boundary")
        amount=0.
        if success:
            event=success[0]
            idx=event["step"]
            question=tape.tape[idx-1]
            proof=gate[0]["proof"]
            start=question["dispatched_monotonic_seconds"]
            end=question["return_monotonic_seconds"]
            time_left=flight.flight[0]["until"]-start
            spent=0.
            for item in flight.flight:
                if item["t"]>start:
                    break
                if item["event"]=="move_start":
                    mark=item["t"]
                if item["event"]=="move_end":
                    spent+=item["t"]-mark
            fee=opt["compute_ms"]/1000.
            if (proof["seconds"]+fee>=time_left or proof["sends"]>cfg["per_arm"]-idx
                    or proof["motion"]+spent+fee>=cfg["motion_budget"]):
                raise ValueError("No support at actual dispatch")
            move=next(v for v in flight.flight if v["event"]=="move_start" and v["t"]>start)
            land=next(v for v in flight.flight if v["event"]=="move_end" and v["t"]>move["t"])
            if (move["key"]!="via-"+event["via"] or move["key"]!=land["key"] or move["t"]<end):
                raise ValueError("No previously paid, uncovered flight")
            amount=min(end-start,land["t"]-move["t"])-fee
        return dict(entered=gate,adopted=len(success),decision=chosen,matched_questions=1,
                    hypothetical_s=actual["elapsed"]-amount,observed_s=actual["elapsed"],
                    saving_s=amount,route=flight.route)


def run(source):
    rows=read(source)["final_survey_returns"]
    results=[]
    for folder in sorted(BASE.glob("row-dev??")):
        ep=folder/"flexed"
        if not (ep/"digests.json").exists():
            continue
        cfg=read(folder/"registration.json")["config"]
        if cfg["count"]!=6:
            continue
        # Eligibility comes solely from a prior offer, that call's station,
        # and an existing debt more than one explicit local range away.
        posted=lines(ep/"private/robot/model_calls.jsonl")
        rec={e["call"]:e for e in lines(ep/"private/robot/scheduler.jsonl") if e["event"]=="receipt"}
        covered=False
        for i,r in enumerate(posted,1):
            before=rec.get(i-1,{})
            todo=before.get("remaining",[])
            outer=[k for k in todo if k.startswith("S")]
            debt=[k for k in todo if k.startswith("D")]
            data=r["input"]
            if (len(outer)==1 and debt and before.get("offer") and not data.get("pending_surveys")
                    and data["geometry"]["station"]==outer[0]
                    and min(abs(int(k[1:])-int(outer[0][1:])) for k in debt)*2>cfg["policy"]["leg_span"]):
                covered=True
        if not covered:
            continue
        result=dict(arm=folder.name,source=digest(ep/"digests.json"))
        results.append(result)
        if not audit(ep,cfg)["passed"]:
            result["unsupported"]="failed-reference"
            continue
        try:
            earlier=[v for v in rows if v["group"]<folder.name]
            other=[v for v in rows if v["group"]!=folder.name]
            result["original"]=exercise(ep,cfg,[],False)
            result["chronological"]=exercise(ep,cfg,earlier,True)
            result["leave_layout_out"]=exercise(ep,cfg,other,True)
        except (ValueError,RuntimeError,KeyError) as exc:
            result["unsupported"]=str(exc)[:128]
    return results


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--history",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        p.error("Existing result")
    rows=run(args.history)
    write(args.out,dict(history=digest(args.history),script=digest(Path(__file__)),rows=rows,
        scope="Sealed flight and nonclock request match. Retrospective only. Single pending decision through the next real observation only. Other-layout clocks can postdate these episodes and are never prospective."))
    for e in rows:
        print(e["arm"],e.get("unsupported"),[(k,round(e[k]["saving_s"],2)) for k in
              ("original","chronological","leave_layout_out") if k in e])
