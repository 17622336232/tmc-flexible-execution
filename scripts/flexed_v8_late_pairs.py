"""Six physical stations, fresh synthetic photographs, optional late authority.

The model supplies permission only on its sixth normal inspection result.
No special commands, artificial idle turns, extra budget or recovery labels
are shown to the policy. These are finite controls, not new GPT trials.
"""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from itertools import combinations_with_replacement,product
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_same_grant import Corridor
from scripts.flexed_v8_sweep_lab import Respond,trial


def overlapping_update(history,policy):
    """Deliver a withdrawal while the launch entry is in progress.

    The call has returned but its answer-processing thread stays alive.
    Require an actual launch reservation before making the reply available.
    """
    from threading import Event
    from scripts import flexed_v8_sweep_lab as model
    start,reply,finished=Event(),Event(),Event()
    old=control.RowRobot.log
    def delayed(delay):
        if not start.wait(2.):
            raise RuntimeError("Launch not scheduled")
    def pause(self,kind,**kw):
        old(self,kind,**kw)
        if kind=="id-leg-start" and kw["step"]==8:
            start.set()
            if not reply.wait(2.):
                raise RuntimeError("Answer did not arrive")
        elif kind=="work-update" and kw["call"]==8:
            reply.set()
            if not finished.wait(2.):
                raise RuntimeError("No movement outcome")
        elif kind in ("id-leg-end","id-leg-cancelled") and kw["step"]==8:
            finished.set()
    with patch.object(control.RowRobot,"log",pause),patch.object(model,"sleep",delayed):
        result=late(history,policy,delay=.009,leg=True,change="on_pair_leg")
    if not all(v.is_set() for v in (start,reply,finished)):
        raise RuntimeError("Timing control not exercised")
    return result


def late(history,opt,missing=(),*,method="without-history",delay=0.,change=None,early=False,bits=(True,)*6,leg=False):
    log=[]
    actions=[]
    calls=[]
    if len(bits)!=6 or any(type(x) is not bool for x in bits):
        raise ValueError("Six ordered inspection outcomes required")
    if any(k not in {"D%d"%(i+1) for i,flag in enumerate(bits) if flag} for k in missing):
        raise ValueError("Cannot omit an unreleased field")
    begin=monotonic()
    denials=[]
    if change not in (None,"unrelated","denied","blocked","withdraw","immediate","on_pair_leg","restore-via",
                       "on_pair","on_order","on_owed","urgent","new-denial"):
        raise ValueError("Unknown control")
    redirect=change in ("denied","blocked","withdraw","urgent","new-denial")
    class Reply(Respond):
        def request(self,prompt,data,images):
            pair=data.get("pending_details")
            self.delay=delay if pair else 0.
            r=super().request(prompt,data,images)
            if self.calls==1:
                r.pop("work")
            if (early and self.calls==1 or not early and data["geometry"]["station"]=="S6"):
                r.update(work=dict(self.scope,on_order="any_released",on_pair="released_pair"))
                if leg:
                    r["work"]["on_pair_leg"]="released_leg"
            if change=="unrelated" and self.calls==9:
                r.update(work=dict(self.scope,on_pair="released_pair",on_order="any_released",on_record="cancel"))
            if pair and change not in (None,"unrelated","denied","blocked","new-denial") and pair[0]["station"]=="D6":
                if change in ("immediate","urgent"):
                    r["action"]["immediate"]=True
                else:
                    r.update(work=dict(self.scope,on_pair="released_pair",on_order="any_released"))
                    key={"withdraw":"on_pair","restore-via":"on_pair_leg"}.get(change,change)
                    r["work"][key]="cancel"
            calls.append(dict(input=dict(station=data["geometry"]["station"],
                       pending=[v["station"] for v in pair or []]),
                       output=deepcopy(r),return_monotonic_seconds=monotonic()))
            return r

    class Stops(list):
        def append(self,k):
            t=monotonic()
            actions.append((self.at,t,"move",k))
            self.at=t
            super().append(k)

    class Rig(Corridor):
        def query(self,p):
            if (change=="restore-via" and self.active=="D4" and p==self.goals["D5"]
                    and any(x["event"]=="id-leg-restore" for x in log)):
                denials.append(("D4","D5"))
                e=ValueError("Direct reverse leg refused by the synthetic map")
                e.code="goal_unobserved"
                e.evidence={"map_query_reason":"not_known_free"}
                raise e
            if (redirect and self.active=="D4" and (p==self.goals["D3"] or
                    p==self.goals["D2"] and (change=="blocked" or change=="new-denial"
                    and any(x["event"]=="detail-partner-change" for x in log)))):
                denials.append((self.active,"D3" if p==self.goals["D3"] else "D2"))
                e=ValueError("Simulated direct query refusal")
                e.code="goal_unobserved"
                e.evidence={"map_query_reason":"not_known_free"}
                raise e
            return super().query(p)
        def move(self,k,**kw):
            if not isinstance(self.route,Stops):
                self.route=Stops(self.route)
            self.route.at=monotonic()
            super().move(k,**kw)
        def photograph(self):
            t=monotonic()
            key=super().photograph()
            actions.append((t,monotonic(),"photo",self.active))
            return key

    class Monitor(control.RowRobot):
        def log(self,event,**kw):
            log.append(dict(event=event,t=monotonic(),**deepcopy(kw)))
            return super().log(event,**kw)

    with patch.object(control,"RowRobot",Monitor):
        r=trial(history,bits=bits,missed=tuple(missing),actor_type=Reply,
                flight_type=Rig,method=method,**opt)
    if len(calls)!=r["dispatches"] or r["dispatches"]>14:
        raise ValueError("Incorrect charged attempts")
    if not early and (any("work" in v["output"] for v in calls[:6]) or "work" not in calls[6]["output"]
          or r["questions"][:6]!=[["S%d"%i] for i in range(1,7)]):
        raise ValueError("Changed prefix before permission")
    from research.flexed_v8.detail_audit import validate
    paths=validate(log,calls,actions,opt,slots=14,until=begin+720.,motion=240.,strict=r["complete"])
    mutations=[]
    for event in log:
        if event["event"]!="detail-choice" or event["why"]!="reassigned-pair":
            continue
        for label in ("origin","duplicate","overdraft","slots","old-permit","receipt","foreign-pair","missing"):
            bad=deepcopy(log)
            decision=next(x for x in bad if x["event"]=="detail-choice" and x["step"]==event["step"])
            proof=decision["proof"]
            if not any(v["step"]==event["step"] for v in paths):
                break
            if label=="origin":
                decision["original_target"]=decision["target"]
            if label=="duplicate":
                proof["packets"][-1][0]=decision["target"]
            if label=="overdraft":
                proof["motion"]-=1
            if label=="slots":
                decision["necessity"]["first_single_minimum"]=decision["necessity"]["remaining"]
            if label=="old-permit":
                next(x for x in bad if x["event"]=="work-update" and x["call"]==decision["step"]-1)["on_pair"]=False
            if label=="receipt":
                next(x for x in bad if x["event"]=="receipt" and x["call"]==decision["step"]-1)["remaining"].pop()
            if label=="foreign-pair":
                next(x for x in bad if x["event"]=="detail-partner-change")["selected"]="D6"
            if label=="missing":
                proof["miss_allowance"]-=1
            try:
                validate(bad,calls,actions,opt,slots=14,until=begin+720.,motion=240.,strict=r["complete"])
            except ValueError:
                mutations.append(label)
            else:
                raise ValueError("Accepted damaged proof "+label)
    selected=[dict(call=e["step"],selected=e["selected"],why=e["why"],
                   left=e.get("proof",{}).get("miss_allowance"),plans=e.get("proof",{}).get("packets"))
              for e in log if e["event"]=="detail-choice"]
    ids=[v["input"]["pending"] for v in calls if v["input"]["pending"]]
    spent=[(q["event"],q["step"],q["target"]) for q in log
           if q["event"] in ("id-leg-start","id-leg-continued","id-leg-restore")]
    observed=[e for e in log if e["event"]=="receipt"]
    applied=Counter()
    for e in r["questions"]:
        for k in e:
            if applied[k]<missing.count(k):
                applied[k]+=1
    return dict(missing=list(missing),experienced=dict(applied),method=method,early=early,
           change=change,mask=r["mask"],denials=denials,mutations=mutations,leg=leg,
           sent=r["dispatches"],complete=r["complete"],fields=r["records"],reached=r["order"],
           asks=r["questions"],paired=ids,visits=spent,
           cancelled=[e["step"] for e in log if e["event"]=="id-leg-cancelled"],decisions=selected,transfers=paths,
           decision_ms=sum(r["checks"]),peak_decision_ms=max(r["checks"] or [0.]),
           checks=len(r["checks"]),overruns=sum(a>opt["compute_ms"] for a in r["checks"]),
           remaining=observed[-1]["remaining"],exhausted=r["exhausted"],verified=len(observed),
           authorizations=[e["call"] for e in log if e["event"]=="work-update" and e.get("on_pair")],
           extra=[e for e in log if e["event"].startswith("detail-suffix")])


def grid(h,opt,*,modes=("without-history","flexed")):
    sites=tuple("D%d"%i for i in range(1,7))
    outputs=[late(h,opt,loss,method=mode) for mode in modes
              for n in range(4) for loss in combinations_with_replacement(sites,n)]
    checks=[late(h,opt,loss,delay=.055,change=v) for loss in ((),("D6",),("D5","D6"))
            for v in (None,"on_pair","on_order","on_owed","immediate")]
    extras=[late(h,opt,("D5","D5","D5","D5"),method=mode) for mode in modes]
    return dict(rows=outputs,interruptions=checks,outside=extras)


def boundaries(h,opt):
    # All four- and five-positive arrangements. One or three actual
    # omissions at either endpoint force a repair before or after a pair.
    rows=[]
    for mode in ("without-history","flexed"):
        for bits in product((True,False),repeat=6):
            if sum(bits) not in (4,5):
                continue
            order=["D%d"%(i+1) for i,v in enumerate(bits) if v]
            for lost in ((),(order[-1],),(order[-1],)*3,(order[0],)*3):
                rows.append(late(h,opt,lost,method=mode,bits=bits))
    changes=[late(h,opt,loss,method=m,change=k) for m in ("without-history","flexed")
             for k,loss in (("unrelated",("D6","D3")),("denied",("D3","D3")))]
    rejected=[late(h,opt,("D3","D3"),method=m,change=k) for m in ("without-history","flexed")
              for k in ("blocked","withdraw","urgent","new-denial")]
    return dict(boundaries=rows,changes=changes,rejected=rejected)


def movement(h,opt):
    """Same six late or early grants, always retaining independent submission."""
    entries=[]
    for early in (False,True):
        for leg in (False,True):
            for rule in ("experience","fixed-fewest","fixed-separate"):
                method="flexed" if rule=="experience" else "without-history"
                q=late(h,dict(opt,fixed_separate=rule=="fixed-separate"),method=method,
                       delay=.06,leg=leg,early=early)
                entries.append(dict(q,rule=rule))
    return dict(ordered=entries,changes=[late(h,opt,delay=.06,leg=True,change=k) for k in
                       ("on_order","on_owed","on_pair","on_pair_leg","restore-via","immediate")],
                losses=[late(h,opt,miss,delay=.06,leg=True) for miss in
                        [("D6",),("D5",),("D5","D6"),("D5","D4","D2")]])


def earlier_cuts():
    """Count first all-front receipts with at least two unfilled IDs.

    No retrospective pairing permission. Only a slot diagnostic under
    the original cap and the full three repair scenario. No missing-log
    position can be considered a negative observation.
    """
    from research.flexed_v8.referee import lines
    from scripts.flexed_v8_packet_replay import verified
    from scripts.flexed_v8_mobile_analysis import BASE
    levels={}
    for label,through in (("dev",20),("pressure",4)):
        entries=[]
        levels[label]=entries
        for i in range(1,through+1):
            group=BASE/("row-%s%02d"%(label,i))
            reg=group/"registration.json"
            cfg=read(reg)["config"]
            for name in cfg["order"]:
                ep=group/name
                entry=dict(layout=cfg["id"],arm=name,registry=digest(reg))
                entries.append(entry)
                if not ep.exists():
                    entry.update(status="not-started")
                    continue
                file=verified(ep)
                entry.update(seal=digest(ep/"digests.json"),status="no-ledger")
                if not (ep/"private/robot/scheduler.jsonl").is_file():
                    continue
                journal=lines(file("private/robot/scheduler.jsonl"))
                jobs=lines(file("private/robot/model_calls.jsonl"))
                entry.update(status="no-cut")
                for receipt in journal:
                    if receipt["event"]!="receipt":
                        continue
                    left=receipt["remaining"]
                    if len(left)<2 or any(not k.startswith("D") for k in left):
                        continue
                    q=receipt["call"]
                    if not 1<=q<=len(jobs) or jobs[q-1].get("error"):
                        raise ValueError("Missing question at historical cut")
                    slots=cfg["per_arm"]-q
                    entry.update(status="cut",call=q,remaining=len(left),slots=slots,
                          full_serial_slots=len(left)+4,tight=slots<len(left)+4)
                    break
    return levels


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--prior",type=Path)
    src.add_argument("--archive-counts",action="store_true")
    ap.add_argument("--out",type=Path,required=True)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--boundaries",action="store_true")
    mode.add_argument("--legs",action="store_true")
    args=ap.parse_args()
    if args.archive_counts:
        result=earlier_cuts()
        write(args.out,dict(groups=result,program=digest(Path(__file__)),
              scope="Historical controller ledgers. No new authority, recovery promise, scores or service calls."))
        for label,q in result.items():
            print(label,Counter(x["status"] for x in q),[(x["layout"],x["arm"]) for x in q if x.get("tight")])
        raise SystemExit(0)
    cfg=Path("config/flexed_v8_pressure_05.json" if args.legs else "config/flexed_v8_mobile_20.json")
    h=read(args.prior)
    if any(digest(Path(p))!=v for p,v in h["sources"].items()):
        raise ValueError("Different sealed experience")
    results=(movement if args.legs else boundaries if args.boundaries else grid)(h,read(cfg)["policy"])
    files=[cfg,args.prior,Path(__file__),Path("scripts/flexed_v8_sweep_lab.py"),
           Path("scripts/flexed_v8_same_grant.py"),*sorted(Path("research/flexed_v8").glob("*.py"))]
    write(args.out,dict(results,files={str(f):digest(f) for f in files},
        scope="Synthetic receipts only. No natural score or latency. Do not add to prior or comparison table."))
    for name,rows in results.items():
        print(name,Counter((q["method"],q["complete"]) for q in rows))
