"""Exercise pre-positioning and paid restoration in the actual control loop.

All images and answers here are synthetic. A separate offline study uses
sealed service and flight records. Neither can be counted as an online run.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_same_grant import Corridor
from scripts.flexed_v8_sweep_lab import Respond,trial

DEV=Path("config/flexed_v8_mobile_16.json")


class Proposal(Respond):
    """Supply only actual current records, require one named earlier ID."""
    def request(self,prompt,data,images):
        stage=data.get("pending_surveys",[])
        station=data["geometry"]["station"]
        self.delay=.046 if stage or station=="D6" or self.behavior=="slow-all" else 0.
        result=super().request(prompt,data,images)
        if stage and station=="S3" and self.behavior!="unasked":
            # This is obtained through the actor's observations only.
            target=next(("D"+k[1:] for k in ("S3","S2","S1") if self.done.get(k) is True),None)
            if target:
                result["action"]=dict(type="move",goal=target)
        if stage and station=="S6":
            if self.behavior=="withdraw":
                result["work"]=dict(self.scope,on_owed="cancel")
            elif self.behavior=="urgent":
                result["action"]["immediate"]=True
            elif self.behavior=="other":
                result["action"]=dict(type="move",goal="D1")
            elif self.behavior in ("same","same-urgent","same-revoked"):
                result["action"]=dict(type="move",goal="D3")
                if self.behavior=="same-urgent":
                    result["action"]["immediate"]=True
                if self.behavior=="same-revoked":
                    result["work"]=dict(self.scope,on_owed="cancel")
            elif self.behavior=="local":
                result["action"]=dict(type="record")
            elif self.behavior in ("tight","slow-all","repair-revoke") and self.done.get("S4") is True:
                result["action"]=dict(type="move",goal="D4")
            elif self.behavior=="raise":
                raise TimeoutError("Synthetic failure during transfer")
        if self.behavior=="repair-revoke" and data.get("pending_recheck"):
            result["work"]=dict(self.scope,on_owed="cancel")
            result["action"]=dict(type="record")
        if self.behavior in ("tight","slow-all") and data.get("pending_recheck"):
            result["action"]=dict(type="record")
        if self.behavior in ("tight","slow-all") and not data.get("pending_recheck") and station=="D4" and "D4" in self.done:
            if self.done.get("S6") is True and "D6" not in self.done:
                result["action"]=dict(type="move",goal="D6")
        return result


def clocked(h,case="follow",tail=(False,False,False),loss=(),*,method="without-history",
            earlier=(True,False,True),remaining=None,travel=None,signals=None,**options):
    cfg=read(DEV)
    opt=dict(cfg["policy"],packet_stage=True)
    opt.update(options)
    class Monitor(control.RowRobot):
        def log(self,event,**data):
            if event=="sweep-ready" and tuple(data["group"])==("S4","S5","S6"):
                if remaining is not None:
                    self._end=min(self._end,monotonic()+remaining)
                if travel is not None:
                    self.motion_limit=self.flight.motion+travel
            if signals is not None and (event.startswith("packet-") or event=="sweep-repair"):
                signals.append(dict(event=event,at=self.active(),**{k:v for k,v in data.items() if k!="at"}))
            super().log(event,**data)
    with patch.object(control,"RowRobot",Monitor):
        return trial(h,bits=earlier+tail,missed=loss,behavior=case,method=method,
                flight_type=Corridor,actor_type=Proposal,**opt)


def controls(h):
    for bits in product((False,True),repeat=3):
        yield clocked(h,tail=bits)
    for bits in product((False,True),repeat=3):
        for permitted in (False,True):
            yield dict(clocked(h,"same",bits,same_owed_goal=permitted),same_owed_goal=permitted)
    for key in ("same-urgent","same-revoked","other"):
        yield dict(clocked(h,key,(True,False,True),same_owed_goal=True),same_owed_goal=True)
    for key in ("withdraw","urgent","other","unasked"):
        yield clocked(h,key)
    for omitted in (("S6",),("S5","S6"),("S4","S5","S6")):
        yield clocked(h,"local",loss=omitted)
    for omitted in (("S5",),("S5","S5"),("S5","S5","D3"),("S5","S5","S5")):
        yield clocked(h,"tight",(True,True,True),omitted)
    yield clocked(h,"repair-revoke",(True,False,True),("S5","S6"))
    yield clocked(h,remaining=680.)
    yield clocked(h,travel=211.)
    yield clocked(h,earlier=(True,True,False),remaining=687.,travel=217.)
    yield clocked(h,"tight",(True,True,True),("S5","S5","D3"),remaining=687.,travel=217.)
    for change in ({},{"disable_packet_spare_credit":True},{"disable_packet_overlap_credit":True}):
        x=clocked(h,"slow-all",(True,True,True),("S5","S5","D3"),remaining=687.,travel=217.,**change)
        yield dict(x,overrides=change)
    yield clocked(h,method="flexed")
    yield clocked(h,method="flexed",earlier=(False,True,False))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        p.error("Existing evidence")
    h=read(args.prior)
    rows=[]
    failures=[]
    events=[]
    try:
        for q in controls(h):
            rows.append(q)
        try:
            clocked(h,"raise",signals=events)
        except TimeoutError as error:
            if str(error)!="Synthetic failure during transfer":
                raise
        if not events or events[-1]["event"]!="packet-stage-restored" or events[-1]["at"]!="S6":
            raise ValueError("Interrupted service did not restore the original position")
    except Exception as exc:
        failures.append(dict(example=len(rows),kind=type(exc).__name__,reason=str(exc)[:160]))
        raise
    finally:
        write(args.out,dict(prior=digest(args.prior),program=digest(Path(__file__)),rows=rows,
            interruption=events,failures=failures,scope="Scripted closed-loop controls. No external service."))
        print("finished",len(rows),"complete",sum(r["complete"] for r in rows),failures)
        print(Counter(e["event"] for r in rows for e in r["packet_stages"]))
