"""Adversarial controls on the deployed loop, synthetic camera and reply only."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

from research.flexed_v8 import mobile_execution as control,packet_audit
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_packet_controls import Proposal,Corridor,DEV
from scripts.flexed_v8_sweep_lab import Timeline,SITES
from scripts.flexed_v8_diagnostics import write


def check(h,variant,*,tail=(False,False,True),older=(False,True,False),redirect=True,mode="without-history",
          arrival=None,grant=True,overrides=None,challenge=False):
    body=[]
    intervals={}
    calls=[]
    loss={"reissue":("D6",),"twice":("D6","D6"),"missing":("S5",)}.get(variant,())
    cfg=read(DEV)
    policy=dict(cfg["policy"],packet_stage=True,pair_details=False,rejoin_on_reply=True,
                same_owed_goal=True,disable_redirection=not redirect)
    if arrival:
        policy.update(renew_return_budget=True,price_future_order=True,released_order=True,transfer_motion=True,
                      many_order=True)
        policy.update(overrides or {})
    public=dict(policy=policy,motion_budget=cfg["motion_budget"])

    class Map(Corridor):
        checks=0
        def query(self,pose):
            if self.active=="S4" and self.route[-1:]==["via-S4"] and pose==self.goals["D6"]:
                self.checks+=1
                if variant=="late" and self.checks==2:
                    from time import sleep
                    sleep(.046)
                if variant=="unavailable" or (variant=="changed-map" and self.checks>1):
                    e=ValueError("Simulated directional change")
                    e.code="goal_unobserved"
                    e.evidence={"map_query_reason":"not_known_free"}
                    raise e
            return super().query(pose)
        def move(self,k,**kw):
            if self.active=="S4" and k=="D6" and variant=="in-flight":
                self.motion+=.1
                raise RuntimeError("Synthetic unconfirmed movement")
            start=monotonic()
            n=len(self.route)
            super().move(k,**kw)
            body.append((start,monotonic(),"move",self.route[n]))
        def photograph(self):
            start=monotonic()
            name=super().photograph()
            body.append((self.frames[name]["camera_begin"],monotonic(),"photo",self.active))
            return name

    class Actor(Proposal):
        def request(self,prompt,data,images):
            start=monotonic()
            reply=super().request(prompt,data,images)
            if self.calls==3 and arrival:
                if variant=="repeat":
                    old=calls[1]["output"]["action"]
                    if old.get("type")!="move" or str(old.get("goal"))[:1]!="D":
                        raise ValueError("No earlier request to repeat")
                    reply["action"]=deepcopy(old)
                if variant=="cancel-order":
                    reply["work"]=dict(self.scope,on_order="cancel")
                if variant=="one-time":
                    reply["work"]=dict(self.scope,on_order="any_released")
            if self.calls==3 and variant in ("coordinate","far-coordinate"):
                pose=data["scene_conditions"]["service_poses"]["D6"]
                reply["action"]["goal"]=dict(pose,x=pose["x"]+(.01 if variant=="coordinate" else .07))
            intervals[self.calls]=(start,monotonic())
            calls.append(dict(input=deepcopy(data),output=deepcopy(reply)))
            return reply

    case=variant if variant in ("same-urgent","same-revoked","same","local","urgent","withdraw","tight","other") else "follow"
    if arrival and variant in ("late","changed-map","unavailable","in-flight","cancel-order","one-time","reissue","twice"):
        case="same"
    actor=Actor(older+tail,loss,case,0.)
    with TemporaryDirectory() as temp,patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="test")):
        root=Path(temp)
        if arrival and grant:
            actor.scope.update(on_order="any_released")
        actor.directory=root
        flight=Map(root/"photos")
        flight.visited={}
        r=control.RowRobot(flight,dict(h,leg_span=policy["leg_span"]),public,root)
        r.costs.update=lambda *a,**k:None
        outcome=dict(variant=variant,enabled=redirect,mode=mode,complete=False,order=flight.route)
        from research.flexed_v8 import landed_order
        choose=landed_order.choose
        def comparison(s,k,g,history,opt,policy_name):
            # Hold the incoming physical state and all later decisions fixed.
            # Intervene only on the optional first post-receipt choice.
            return choose(s,k,g,history,opt,arrival if arrival and arrival!="as-coded" else policy_name)
        try:
            with patch.object(landed_order,"choose",comparison):
                result,stats=control.run(r,cfg["instruction"],root,lambda *a,**k:None,cfg["deadline"],
                    model=actor,trace=Timeline(root/"timeline.jsonl"),method=mode,settings=public,started=monotonic())
        except (RuntimeError,ValueError) as failure:
            outcome.update(error=str(failure))
            result={}
        journal=lines(root/"scheduler.jsonl")
        stages=[v for v in journal if v["event"].startswith("packet-stage-")]
        outcome.update(stages=[x["event"] for x in stages],calls=actor.calls,questions=actor.issued,
                       applied=[v.get("requested") for v in stages if v["event"]=="packet-stage-redirect"],
                       advances=[v["site"] for v in journal if v["event"]=="advance"],
                       timings=[v["compute_s"]*1000 for v in journal if v["event"] in
                            ("return-join-check","packet-stage-choice")])
        if arrival:
            outcome.update(landing=[x for x in journal if x["event"]=="landed-order"],
                           waiting=[(e["selected"],e["why"]) for e in stages if e["event"]=="packet-stage-choice"],
                           normal_order=[(e["selected"],e["why"]) for e in journal if e["event"]=="released-order"],
                           normal_checks=[e for e in journal if e["event"]=="released-order"],
                           order_applied=[v["requested"] for v in stages if v["event"]=="packet-stage-reordered"],
                           timing_ms=[v["compute_s"]*1000 for v in journal if v["event"]=="landed-order"],
                           raw_target=(calls[2]["output"].get("action") or {}).get("goal") if len(calls)>=3 else None,
                           observed_target=actor.requests[3]["geometry"]["station"] if len(actor.requests)>3 else None)
        if not result:
            if arrival and "packet-stage-failed" in outcome["stages"]:
                receipts={v["call"]:v for v in journal if v["event"]=="receipt"}
                outcome.update(audit=packet_audit.verify(journal,intervals,body,
                    dict(strict=False,evidence={}),receipts,calls,policy))
            return outcome
        expected=set(SITES)|{"D"+s[1:] for s,b in zip(SITES,older+tail) if b}
        receipts={v["call"]:v for v in journal if v["event"]=="receipt"}
        evidence={}
        for item in result["records"]:
            frame=item["evidence_image_id"]
            src=read(root/(frame+".json"))
            k=src["key"]
            i=next(j for j,v in receipts.items() if frame in v["source_ids"] and k in v["accepted"])
            evidence[k]=dict(source=frame,call=i,camera=src["camera_begin"])
        outcome["complete"]=(result["outcome"]=="accepted" and set(evidence)==expected and
            len(expected)==len(result["records"]) and r.ledger.facts==actor.done and not r.ledger.violations
            and not r.ledger.conflict and flight.active=="H" and not r.ledger.outstanding
            and stats["calls"]==len(calls)<=cfg["per_arm"] and not any(actor.missing.values()))
        grade=dict(strict=outcome["complete"],evidence=evidence)
        try:
            outcome.update(audit=packet_audit.verify(journal,intervals,body,grade,receipts,calls,policy))
            if challenge and outcome.get("order_applied"):
                rejected=[]
                for key in ("order","source","time","budget","visit","target","raw",
                            "raw-grant","raw-defer","cancel","reprice","next-action","next-pose"):
                    items=deepcopy(journal)
                    motions=list(body)
                    send=deepcopy(calls)
                    chk=next(z for z in items if z["event"]=="landed-order")
                    actual=next(z for z in items if z["event"]=="packet-stage-reordered")
                    if key=="order":
                        next(z for z in items if z["event"]=="work-update" and z["call"]==3)["on_order"]=False
                    elif key=="source":
                        chk["sources"][actual["requested"]]="unsupported"
                    elif key=="time":
                        chk["t"]=intervals[3][0]
                    elif key=="budget":
                        chk["proof"]["sends"]=1
                    elif key=="target":
                        actual["requested"]=actual["target"]
                    elif key in ("raw-grant","raw-defer"):
                        del send[0]["output"]["work"]["on_order" if key=="raw-grant" else "on_owed"]
                    elif key=="cancel":
                        send[2]["output"]["work"]=dict(send[0]["output"]["work"],on_order="cancel")
                    elif key=="reprice":
                        chk["proof"].update(seconds=1.,motion=1.)
                    elif key=="next-action":
                        send[3]["input"]["recent_actions"][-1]["action"]["goal"]=actual["target"]
                    elif key=="next-pose":
                        send[3]["input"]["geometry"]["station"]=actual["target"]
                    elif key=="raw":
                        send[2]["output"]["action"]["goal"]=actual["requested"]
                    else:
                        idx=next(i for i,e in enumerate(motions) if e[0]>=actual["began"])
                        motions[idx]=(*motions[idx][:3],actual["target"])
                    try:
                        packet_audit.verify(items,intervals,motions,grade,receipts,send,policy)
                    except ValueError:
                        rejected.append(key)
                outcome["challenges"]=rejected
        except (ValueError,KeyError) as failure:
            outcome.update(rejected=str(failure))
        return outcome


VARIANTS=("follow","reissue","twice","coordinate","changed-map","unavailable","in-flight",
          "withdraw","urgent","local","missing")


def run(h):
    records=[check(h,k) for k in VARIANTS]
    records.append(check(h,"follow",redirect=False))
    return dict(rows=records,scope="Controlled observations and actor only. No empirical service result.",
        versions={str(p):digest(p) for p in [Path(__file__),Path(packet_audit.__file__),Path(control.__file__),
            Path("research/flexed_v8/packet_stage.py"),Path("research/flexed_v8/return_join.py")]})


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("prior",type=Path)
    ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    if args.out.exists():
        ap.error("Fresh output required")
    tests=run(read(args.prior))
    write(args.out,tests)
    for row in tests["rows"]:
        print(row["variant"],row["complete"],row["order"][6:10],row.get("error"),row.get("rejected"))
