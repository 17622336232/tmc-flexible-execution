"""Exercise the actual observation loop with controlled, local answers only.

Keep synthetic sensor data, answer latency and labels out of all empirical
clocks. The actor never receives any of the arbiter's expected results.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations_with_replacement,product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
from unittest.mock import patch

from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_repair_loop import Answers,Row,SITES,Timeline,record,ModelAttemptLimitExceeded

DEVELOPMENT=Path("config/flexed_v8_pressure_02.json")


class Respond(Answers):
    def __init__(self,bits,omitted,behavior,delay):
        super().__init__(bits,0,delay)
        self.sites=SITES[:len(bits)]
        self.scope.update(sweep=list(self.sites),on_owed="on_return")
        self.missing=Counter(omitted)
        self.issued=[]
        self.tried=set()
        self.behavior=behavior
        self.asked=[]
        self.repairs=[]
        self.observed=set()
        if behavior=="no-consent":
            self.scope.pop("on_owed")

    def request(self,prompt,data,images):
        if self.calls>=self.request_budget.limit:
            raise ModelAttemptLimitExceeded("Control replay budget")
        self.requests.append(data)
        self.calls+=1
        signal=self.dispatch_signal
        if signal and self.delay:
            signal.set()
            sleep(self.delay)
        if self.calls==1:
            return dict(work=self.scope,action=dict(type="move",goal="S1"))
        here=data["geometry"]["station"]
        if here=="H":
            return dict(action=dict(type="submit"),report=dict(outcome="accepted",include_verified=True))
        items=data.get("pending_surveys") or data.get("pending_details") or [data.get("pending_recheck")
                        or dict(station=here,image_id=data["current_image_id"])]
        names=control.shown_ids(data)
        if (len(names)!=len(images) or len(set(names))!=len(names)
                or self.calls!=len(self.requests)):
            raise ValueError("Attachment or dispatch accounting")
        self.issued.append([v["station"] for v in items])
        rows=[]
        for field in items:
            k,src=field["station"],field["image_id"]
            picture=read(self.directory/(src+".json"))
            if (src not in names or picture["key"]!=k or
                    picture["sha256"]!=sha256(images[names.index(src)]["data"]).hexdigest()):
                raise ValueError("Unattached evidence")
            if k.startswith("D") and self.done.get("S"+k[1:]) is not True:
                raise ValueError("Unreleased detail")
            if k in self.done:
                raise ValueError("Repeated settled field "+k)
            if picture["exposure"] in self.observed:
                raise ValueError("Same image reused as a fresh repair")
            self.observed.add(picture["exposure"])
            self.tried.add(k)
            self.asked.append(k)
            if data.get("pending_recheck"):
                self.repairs.append(k)
            if self.missing[k]:
                self.missing[k]-=1
                continue
            self.done[k]=self.labels[k] if k.startswith("S") else "ID-4"+k[1:]
            rows.append(record(k,self.done[k],src))
        result=dict(records=rows)
        unvisited=[v for v in self.sites if v not in self.tried]
        open_s=[v for v in self.sites if v not in self.done]
        released=["D"+v[1:] for v in reversed(self.sites) if self.done.get(v) is True and "D"+v[1:] not in self.done]
        if self.calls==2 and self.behavior in ("cancel","immediate","request-id") and released:
            if self.behavior=="cancel":
                result["work"]=dict(self.scope,on_owed="cancel")
            result["action"]=dict(type="move",goal=released[0],immediate=self.behavior=="immediate")
            return result
        if unvisited:
            goal=unvisited[0]
        elif (open_s and (data.get("pending_surveys") or data.get("pending_recheck"))
              and any(k not in self.repairs for k in open_s)):
            return dict(result,action=dict(type="record"))
        elif open_s:
            goal=open_s[0]
        else:
            goal=released[0] if released else "H"
        result["action"]=(dict(type="record") if goal==here else dict(type="move",goal=goal))
        return result


def trial(history,bits=(True,)*6,missed=(),behavior="follow",method="flexed",delay=0.,enabled=True,flight_type=Row,actor_type=None,**options):
    cfg=read(DEVELOPMENT)
    if len(bits) not in (3,4,5,6):
        raise ValueError("Unsupported row size")
    sites=SITES[:len(bits)]
    if sites!=SITES:
        cfg["instruction"]=cfg["instruction"].replace("六个工位",str(len(bits))+"个工位")
    policy=dict(cfg["policy"],sweep_pipeline=enabled,count_deadlines=True)
    policy.update(options)
    # Only the public capability parameters reach the ordinary controller.
    public=dict(policy=policy,motion_budget=cfg["motion_budget"])
    actor=(actor_type or Respond)(bits,missed,behavior,delay)
    with TemporaryDirectory() as tmp,patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="test")):
        root=Path(tmp)
        actor.directory=root
        flight=flight_type(root/"photos")
        if sites!=SITES:
            from scripts.flexed_v8_row import stops
            flight.goals=dict(stops(len(bits)),H=flight.goals["H"])
            def snapshot():
                v=flight.goals[flight.active]
                return dict(position={k:v[k] for k in "xyz"},yaw=v["yaw"])
            flight.snapshot=snapshot
        flight.visited={}
        r=control.RowRobot(flight,dict(history,leg_span=policy["leg_span"]),public,root)
        r.costs.update=lambda *a,**k:None
        result,stats=control.run(r,cfg["instruction"],root,lambda *args,**kw:None,cfg["deadline"],
               model=actor,trace=Timeline(root/"timeline.jsonl"),method=method,settings=public,started=monotonic())
        log=lines(root/"scheduler.jsonl")
        needed=set(sites)|{"D"+s[1:] for s,b in zip(sites,bits) if b}
        records=result["records"]
        done=(result["outcome"]=="accepted" and len(records)==len(needed)
              and set(r.ledger.facts)==needed and r.ledger.facts==actor.done
              and not r.ledger.violations and not r.ledger.conflict and actor.calls<=cfg["per_arm"]
              and not any(actor.missing.values()) and flight.route[-1]=="H"
              and actor.requests[-1]["geometry"]["station"]=="H" and not r.intent.on_finish
              and all(read(root/(entry["evidence_image_id"]+".json"))["key"]==
                      (entry["object_id"] if "cracked" in entry["facts"] else "D"+entry["object_id"][1:])
                      for entry in records))
        return dict(method=method,enabled=enabled,mask="".join("1" if b else "0" for b in bits),
            behavior=behavior,omitted=list(missed),complete=done,dispatches=actor.calls,records=len(records),
            consumed=sum(len(fields) for fields in actor.issued),photos=len(flight.frames),order=flight.route,
            questions=actor.issued,held=actor.repairs,
            advances=[(v["step"],v["site"]) for v in log if v["event"] in ("advance","advance-followup")],
            transfers=[v for v in log if v["event"].startswith("survey-transfer-")],
            remaining_orders=[v for v in log if v["event"]=="remaining-order"],
            order_outcomes=[v for v in log if v["event"].startswith("remaining-order-")],
            released_orders=[v for v in log if v["event"]=="released-order"],
            intervening=[v for v in log if v["event"].startswith("intervening-") or
                         v["event"]=="selection" and (v.get("inserted") or v.get("direct_alternative"))],
            later=[(v["step"],v["at"],v.get("why"),v.get("target")) for v in log
                       if v["event"]=="selection" and v["at"].startswith("D")],
            transits=[v for v in log if v["event"].startswith("transit-")],
            shared=[v for v in log if v["event"].startswith("common-route-")],
            packet_stages=[v for v in log if v["event"].startswith(("packet-stage-","packet-repair-"))],
            packet_events=[v for v in log if v["event"] in ("adopt-exposure","sweep-spare",
                "sweep-repair","paired-input","receipt","return-protection","advance",
                "sweep-local-repair","sweep-repair-revoked","postponed","packet-repair-ready","selection")]
                if policy.get("packet_stage") else [],
            opened=[v["group"] for v in log if v["event"]=="sweep-ready"],
            initial=[(v["event"],v.get("decision",v).get("why"))
                     for v in log if v.get("step")==2 and v["event"] in
                     ("front-schedule-declined","survey-choice")],
            renewed=[(v["packet"],v["carried"],v["proof"]["ok"]) for v in log if v["event"]=="sweep-renew"],
            priced=[v["proof"]["packets"] for v in log if v["event"]=="survey-choice"
                and v["selected"]=="combine" and v["proof"].get("mode")=="variable-fronts"],
            spares=sum(v["event"]=="sweep-spare" for v in log),
            rejections=[v.get("reason") for v in log if v["event"] in ("sweep-cancel","sweep-rejected")],
            deferred=[v["site"] for v in log if v["event"]=="postponed"],
            attached=[v for v in log if v["event"].startswith("attached-")],
            checks=[v["compute_s"]*1000 for v in log if "compute_s" in v],
            exhausted=actor.calls==cfg["per_arm"] and not done)


def width_matrix(history,forms=((1,2,3),(1,3,2),(3,3),(2,2,2))):
    """Force only the first legal choice to check all subsequent actions.

    These controls exercise scheduling and the real evidence loop. They do
    not evaluate autonomous selection or claim observed model accuracy.
    """
    from research.flexed_v8 import frontier_batches
    original=frontier_batches.catalogue
    for form in forms:
        def eligible(s,opt):
            return [q for q in original(s,opt) if tuple(map(len,q["packets"]))==form]
        with patch.object(frontier_batches,"catalogue",eligible):
            def single(**kw):
                r=trial(history,method="without-history",enabled=True,flexible_width=True,
                        pair_details=False,compute_ms=125,**kw)
                r["forced"]=form
                r["used"]=bool(r["priced"] and tuple(map(len,r["opened"]))==form)
                return r
            for bits in product((True,False),repeat=6):
                yield single(bits=bits)
            for n in range(1,4):
                for omitted in combinations_with_replacement(SITES+tuple("D"+k[1:] for k in SITES),n):
                    yield single(missed=omitted)
            for behavior in ("follow","cancel","immediate","request-id","no-consent"):
                yield single(behavior=behavior,delay=.06)
            for hidden in (("S1","S2","S3"),("S3","S3","S3"),("S3","S6","D2")):
                yield single(missed=hidden,delay=.06)


def short_rows(history,options):
    """Exhaust the unseen fabricated labels, never disclose them to the scheduler."""
    for n in (3,4,5):
        for method in ("flexed","without-history"):
            for bits in product((False,True),repeat=n):
                yield trial(history,bits,method=method,**options)


def matrix(history,plan,renew=False):
    if plan in ("short","short-original"):
        options=read("config/flexed_v8_pressure_08.json")["policy"]
        options.update(transfer_ordered_clocks=plan=="short")
        yield from short_rows(history,options)
        return
    if plan=="pair-control":
        yield from width_matrix(history,((2,2,2),))
        return
    if plan=="width":
        yield from width_matrix(history)
        return
    if plan=="observations":
        for bits in product((True,False),repeat=len(SITES)):
            for enabled in (False,True):
                for method in ("flexed","without-history"):
                    yield trial(history,bits,enabled=enabled,method=method,sweep_renew=renew)
    elif plan=="losses":
        sites=SITES+tuple("D"+k[1:] for k in SITES)
        for n in range(4):
            for pattern in combinations_with_replacement(sites,n):
                yield trial(history,missed=pattern,sweep_renew=renew)
    elif plan=="concurrent":
        for beh in ("follow","cancel","immediate","request-id","no-consent"):
            for delay in (0.,.055):
                yield trial(history,behavior=beh,delay=delay,sweep_renew=renew)
        for loss in (("S1","S1","S1"),("S2","S3","S4"),("S1","S6","D2"),("D6","D5","D1")):
            yield trial(history,missed=loss,delay=.055,sweep_renew=renew)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("plan",choices=["observations","losses","concurrent","width","pair-control","short","short-original"])
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--renew",action="store_true")
    args=p.parse_args()
    if args.out.exists():
        p.error("Existing results")
    data=[]
    errors=[]
    try:
        for row in matrix(read(args.prior),args.plan,args.renew):
            data.append(row)
    except Exception as exc:
        errors.append(dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        write(args.out,dict(scope="Scripted observations and feedback. No measured flight or model time.",
                script=digest(Path(__file__)),renew=args.renew,plan=args.plan,inputs={str(p):digest(p) for p in [
                    args.prior,DEVELOPMENT,Path(control.__file__),Path("research/flexed_v8/sweep.py"),
                    Path("config/flexed_v8_pressure_08.json"),Path("scripts/flexed_v8_mobile_repair_loop.py"),
                    Path("research/flexed_v8/role_timing.py"),Path("research/flexed_v8/survey_reserve.py"),
                    Path("research/flexed_v8/packet_risk.py"),
                    Path("research/flexed_v8/sweep_runtime.py"),Path("research/flexed_v8/frontier_batches.py")]},rows=data,errors=errors))
        print(len(data),"complete",sum(r["complete"] for r in data),"exhausted",sum(r["exhausted"] for r in data))
