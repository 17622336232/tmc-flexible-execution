"""All 64 six-front outcomes in the actual decision loop with synthetic inputs.

There is no service or external simulation. The actor sees the synthetic
answers only for requested fields, never as a schedule hint. Successful
runs require every expected attached field, H and the extra confirmation.
No synthetic results go to the timing prior or the online table.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
from unittest.mock import patch
import sys

from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from experiments.task_attack.model import ModelAttemptLimitExceeded
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tests"))
from test_flexed_v8_survey_loop import SITES,Row,Ordinary,SURVEY,HISTORY,record,Timeline
sys.path.pop(0)

PROTOCOL=Path("config/flexed_v8_mobile_11.json")


class Answers(Ordinary):
    def __init__(self,bits,loss,delay):
        super().__init__()
        self.labels=dict(zip(SITES,bits))
        self.loss=loss
        self.delay=delay
        self.answers={}
        self.bursts=[]
        self.queue=["D"+k[1:] for k in reversed(tuple(self.labels)) if self.labels[k]]
        self.scope={k:v for k,v in SURVEY.items() if k!="on_finish"}

    def request(self,prompt,data,images):
        if self.calls>=self.request_budget.limit:
            raise ModelAttemptLimitExceeded("The next request is outside the budget")
        self.calls+=1
        self.requests.append(data)
        if self.dispatch_signal and self.delay:
            self.dispatch_signal.set()
            sleep(self.delay)
        if self.calls==1:
            return dict(work=self.scope,action=dict(type="move",goal="S1"))
        at=data["geometry"]["station"]
        if at=="H":
            return dict(action=dict(type="submit"),report=dict(outcome="accepted",include_verified=True))
        rows=[]
        names=control.shown_ids(data)
        sources=data.get("pending_surveys") or data.get("pending_details") or [dict(station=at,image_id=data["current_image_id"])]
        for item in sources:
            key,src=item["station"],item["image_id"]
            if src not in names or len(names)!=len(images):
                raise ValueError("Unattached answer")
            if self.loss and self.queue and key==self.queue[-1]:
                self.bursts.append(src)
                self.loss-=1
                continue
            if key.startswith("S"):
                value=self.labels[key]
            else:
                if self.done.get("S"+key[1:]) is not True:
                    raise ValueError("Illegal approach")
                value="EQ-4"+key[1:]
            self.done[key]=value
            self.answers[key]=src
            rows.append(record(key,value,src))
        # The action may use only fields already observed. Never supply the
        # hidden fault list or a future route to the policy.
        details=["D"+k[1:] for k in reversed(SITES) if self.done.get(k) is True]
        target=next(k for k in list(SITES)+details+["H"] if k not in self.done)
        if target==at:
            return dict(action=dict(type="record"),records=rows)
        return dict(action=dict(type="move",goal=target),records=rows)


def episode(bits,loss,delay=0.,arm="without-history",details=False,history=None,*,pair_motion=False):
    actor=Answers(bits,loss,delay)
    cfg=read(PROTOCOL)
    cfg["policy"].update(pair_details=details,multi_detail=details,dispatch_clock=history is not None,
                         pair_motion=pair_motion)
    # The isolated test uses an artificial receipt delay, no flight clock.
    # Keep the real request count and mission budgets. Include budget overruns.
    with TemporaryDirectory() as tmp,patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="test")):
        root=Path(tmp)
        flight=Row(root/"photos")
        # This synthetic map admits all direct moves. No measured waypoints
        # exist. If a fallback is inspected, its visited set must be empty.
        flight.visited={}
        bot=control.RowRobot(flight,history if history is not None else HISTORY,cfg,root)
        # Synthetic moves are instantaneous, and the receipt's sleep is a
        # synchronization aid. Neither should masquerade as measured timing.
        if history is not None:
            bot.costs.update=lambda *args,**kwargs:None
        report,stats=control.run(bot,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],
            model=actor,trace=Timeline(root/"timeline.jsonl"),method=arm,settings=cfg,started=monotonic())
        log=lines(root/"scheduler.jsonl")
        pairs=[e for e in log if e["event"]=="survey-choice" and e["selected"]=="combine"]
        offered=any(e["proof"].get("mode")=="survey-fallback" for e in pairs)
        required=set(SITES)|set(actor.queue)
        bound=all(read(root/(src+".json"))["key"]==site for site,src in actor.answers.items())
        submitted=(report["outcome"]=="accepted" and actor.requests[-1]["geometry"]["station"]=="H"
                and flight.route[-1]=="H" and set(actor.done)==required and len(report["records"])==len(required)
                and bot.ledger.facts==actor.done and bound and not bot.ledger.violations and not bot.intent.on_finish)
        if stats["calls"]>cfg["per_arm"] or not bound or bot.ledger.violations:
            raise ValueError("Invalid control or accounting")
        ids=[r for r in log if r["event"]=="detail-input"]
        return dict(mask="".join("1" if b else "0" for b in bits),algorithm=arm,loss=loss,delayed=bool(delay),
                detail_pairs=[[f["station"] for f in r["fields"]] for r in ids],
                detail_policy=[(r["at"],r["why"]) for r in log if r["event"]=="detail-choice"],
                advances=sum(e["event"]=="advance" for e in log),
                pair_steps=[(e["event"],e["origin"],e["via"],e["target"]) for e in log
                            if e["event"] in ("id-leg-continued","id-leg-restore")],
                omitted=len(actor.bursts),sent=actor.calls,delivered=submitted,protected=offered,
                calls_left=cfg["per_arm"]-actor.calls,route=flight.route,
                pairs=[(r["at"],r["target"]) for r in pairs],
                renewed=sum(e["event"]=="renew-suffix" and not e["separate"]["ok"] for e in log),
                overruns=sum(e.get("why")=="calculation-limit" for e in log),conditions=len(actor.queue))


def study(arm,delay,details=False,prior=None):
    results=[]
    h=read(prior) if prior else None
    if h is not None:
        h["leg_span"]=read(PROTOCOL)["policy"]["leg_span"]
    for bits in product((False,True),repeat=6):
        for loss in range(4 if any(bits) else 1):
            results.append(episode(bits,loss,delay,arm,details,h))
    summary=[]
    for n in range(4):
        for reserve in (True,False):
            group=[r for r in results if r["loss"]==n and r["protected"]==reserve]
            if not group:
                continue
            summary.append(dict(loss=n,packet_reserve=reserve,runs=len(group),
                            complete=sum(r["delivered"] for r in group),
                            spent_14=sum(r["sent"]==14 for r in group),
                            renewed=sum(r["renewed"] for r in group),
                            ceiling_hits=sum(r["overruns"] for r in group)))
    return dict(source=digest(Path(__file__)),config=digest(PROTOCOL),
                implementation=digest(Path(control.__file__)),arm=arm,delay=delay,detail_control=details,
                prior=digest(prior) if prior else None,summary=summary,events=results,
                scope="Synthetic answer-omission stress on a static aligned row. A single-field witness reserves one omission. A survey fallback reserves three. Each run requires H confirmation. No performance or reliability estimate.")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--arm",choices=["without-history","flexed"],required=True)
    p.add_argument("--delay",type=float,default=0.)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--details",action="store_true")
    p.add_argument("--prior",type=Path)
    a=p.parse_args()
    if not 0<=a.delay<=.2:
        p.error("Small bounded stub time only")
    if a.out.exists():
        p.error("Existing output")
    result=study(a.arm,a.delay,a.details,a.prior)
    write(a.out,result)
    for row in result["summary"]:
        print(row)
