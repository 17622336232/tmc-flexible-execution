"""Deterministic synthetic service interruptions in the ordinary controller.

No real answer or photo is replayed. The responder only reports fields on
actual requested synthetic observations. The trigger is a body event,
not a timing injected into a price estimate. Retain the earlier policy
as a controlled development counterexample.
"""
from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
from pathlib import Path
from threading import Event
from time import monotonic
from unittest.mock import patch

from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_same_grant import Corridor
from scripts.flexed_v8_sweep_lab import trial,Respond

CFG=Path("config/flexed_v8_mobile_18.json")
STOPS=("no-leg","move-S4","photo-S4","backup-S4","move-S5","move-S6","photo-S6")
WORDS=("ordinary","urgent","withdraw","continue")


def check(history,stop,word,*,strict=True,fix=False,no_defer=False,method="without-history",
          first=2,later=5,alter=None,reprice=False):
    if stop not in (*STOPS,"held-first") or word not in WORDS:
        raise ValueError("Unknown test event")
    signal=Event()
    processed=Event()
    log=[]
    body=[]
    calls=[]
    observed=[]
    raw={}
    index={}
    opt=dict(read(CFG)["policy"],strict_sweep_receipt=strict,resume_paused_sweep=fix,
             disable_sweep_deferral=no_defer,hold_sweep_start=stop=="held-first",reprice_paused=reprice)
    committed="D"+str(first)
    def gate(label):
        if stop==label and not signal.is_set():
            signal.set()
            if not processed.wait(2.):
                raise RuntimeError("The requested receipt did not arrive")
    class Rig(Corridor):
        def move(self,k,**kw):
            begin=monotonic()
            n=len(self.route)
            gate("move-"+k)
            super().move(k,**kw)
            # Corridor.move may insert an observed intermediate S. The
            # requested end site, not the first waypoint, owns this span.
            if len(self.route)<=n or self.route[-1] not in (k,"via-"+k):
                raise ValueError("Synthetic actuator missed its endpoint")
            # Unlike a physical flight the synthetic base has no motion clock.
            # Charge the identical interval to the ledger and the verifier.
            finish=monotonic()
            self.motion+=finish-begin
            body.append((begin,finish,"move",self.route[-1]))
        def photograph(self):
            begin=monotonic()
            repeat=any(r["key"]==self.active for r in self.frames.values())
            gate(("backup-" if repeat else "photo-")+self.active)
            name=super().photograph()
            self.frames[name].update(camera_begin=begin)
            raw[name]=deepcopy(self.frames[name])
            body.append((begin,monotonic(),"photo",self.active))
            return name
    class Robot(control.RowRobot):
        def log(self,kind,**data):
            log.append(dict(event=kind,t=monotonic(),**deepcopy(data)))
            super().log(kind,**data)
            if kind=="sweep-spare" and data["step"]==2 and data["site"]=="S3":
                gate("held-first")
            if kind=="receipt" and data["call"]==2:
                processed.set()
    class Actor(Respond):
        def request(self,prompt,data,images):
            reply=super().request(prompt,data,images)
            when=monotonic()
            if self.calls==1:
                self.scope.update(on_order="any_released")
                reply=dict(reply,work=deepcopy(self.scope))
            if self.calls==2:
                if (self.issued!=[["S1","S2","S3"]] or self.done.get("S"+committed[1:]) is not True):
                    raise ValueError("Unexpected first survey")
                if word!="continue":
                    reply["action"]=dict(type="move",goal=committed)
                if word=="urgent":
                    reply["action"]["immediate"]=True
                if word=="withdraw":
                    reply.update(work=dict(self.scope,on_owed="cancel"))
                if stop!="no-leg":
                    self.dispatch_signal.set()
                    if not signal.wait(2.):
                        raise ValueError("Trigger was not reached")
            if alter:
                alter(self,data,reply)
            returned=monotonic()
            self.last_experiment_clock=(self.calls,when,returned)
            for v in list(data["recent_images"])+[dict(image_id=data["current_image_id"])]:
                idx=v["image_id"]
                index[idx]=read(self.directory/(idx+".json"))
            from hashlib import sha256
            observed.append(dict(input=deepcopy(data),output=deepcopy(reply),
                            image_sha256=[sha256(x["data"]).hexdigest() for x in images],
                            dispatched_monotonic_seconds=when,return_monotonic_seconds=returned))
            calls.append(dict(station=data["geometry"]["station"],action=deepcopy(reply["action"]),
                              images=len(images),issue=when,receipt=returned))
            return reply
    bits=tuple(i in (first,later) for i in range(1,7))
    with patch.object(control,"RowRobot",Robot):
        row=trial(history,bits=bits,method=method,flight_type=Rig,actor_type=Actor,**opt)
    if len(calls)!=row["dispatches"] or not processed.is_set() or stop!="no-leg" and not signal.is_set():
        raise ValueError("Invalid causal boundary")
    end=calls[1]["receipt"]
    first_detail=next((a for a,b,kind,k in body if kind=="move" and k.startswith("D")),None)
    if first_detail is None or first_detail<end:
        raise ValueError("Missing or premature initial close-up")
    attached=[k for a,b,kind,k in body if kind=="photo" and k in ("S4","S5","S6") and b<end]
    late=[k for a,b,kind,k in body if kind=="photo" and end<=a<first_detail and k in ("S4","S5","S6")]
    first_id=next((k for a,b,kind,k in body if kind=="move" and k.startswith("D")),None)
    before=bool(attached)
    delayed=committed in row["deferred"]
    invalid=bool((word=="urgent" and (late or first_id!=committed)) or
                 (delayed and (word!="ordinary" or not before)))
    score=dict(stop=stop,word=word,strict=strict,rejoin=fix,disabled=no_defer,first=first,
                later=later,complete=row["complete"],calls=row["dispatches"],frames=row["photos"],
                fields=row["records"],order=row["order"],questions=row["questions"],reserves=row["renewed"],
                evidence_before=attached,late_before_first=late,postponed=delayed,
                violation=invalid,issued=committed,read_first=first_id,events=[x for x in log
                    if x["event"] in ("sweep-arrival-held","sweep-pause","sweep-rejoin","sweep-rejoin-denied",
                        "sweep-cancel","sweep-unused","postponed")],activity=body,receipts=calls)
    if strict:
        from research.flexed_v8.pause_audit import audit
        def verify(items,actions,commands=observed,photos=raw,bound=index):
            return audit(items,commands,photos,bound,actions,opt,limit=14,motion=240.,
                         deadline=body[0][0]+720.,strict=row["complete"])
        result=verify(log,body)
        score["recovery_verified"]=result
        if result:
            rejected=[]
            for reason in ("authority","source","read","command","timing","budget","arrival",
                           "mismatch","replacement","late-photo","priority","proof"):
                items=deepcopy(log)
                scenes=deepcopy(observed)
                frames=deepcopy(raw)
                actions=list(body)
                pause=next(v for v in items if v["event"]=="sweep-pause")
                join=next(v for v in items if v["event"]=="sweep-rejoin")
                choice=next(v for v in items if v["event"]=="survey-choice" and v["step"]==join["step"])
                if reason=="authority":
                    scenes[0]["output"]["work"].pop("on_owed")
                elif reason=="source":
                    pause["source"]="unknown"
                elif reason=="read":
                    scenes[2]["output"]["records"]=[]
                elif reason=="command":
                    scenes[2]["output"]["action"]["immediate"]=True
                elif reason=="timing":
                    join["t"]=scenes[2]["dispatched_monotonic_seconds"]
                elif reason=="budget":
                    join["remaining"]=1.e5
                elif reason=="arrival":
                    actions=[v for v in actions if not (scenes[2]["return_monotonic_seconds"]<=v[0]<=join["t"])]
                elif reason=="mismatch":
                    join["carried"]=["untaken"]
                elif reason=="replacement":
                    scenes[3]["input"]["pending_surveys"][0]["image_id"]=scenes[3]["input"]["current_image_id"]
                elif reason=="late-photo":
                    frames[index[scenes[3]["input"]["current_image_id"]]["exposure"]]["received"]=scenes[3]["return_monotonic_seconds"]
                elif reason=="priority":
                    actions.append((end+.000001,end+.000002,"photo","S4"))
                    actions.sort()
                else:
                    choice["proof"]["seconds"]=1.
                try:
                    verify(items,actions,scenes,frames)
                except (KeyError,ValueError):
                    rejected.append(reason)
            score["rejected"]=rejected
    return score


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("prior",type=Path)
    p.add_argument("--fix",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    h=read(a.prior)
    rows=[check(h,s,k,strict=v,fix=a.fix and v) for s,k,v in product(STOPS,WORDS,(False,True))]
    version={str(f):digest(f) for f in (Path(__file__),Path("research/flexed_v8/sweep_runtime.py"),
             Path("research/flexed_v8/mobile_execution.py"),CFG,a.prior)}
    write(a.out,dict(rows=rows,versions=version,scope="Synthetic event triggers. No online grade or real time estimate."))
    for v in (False,True):
        selected=[z for z in rows if z["strict"]==v]
        print("strict",v,"rows",len(selected),"complete",sum(x["complete"] for x in selected),
              "counterexamples",[(x["stop"],x["word"]) for x in selected if x["violation"]])
