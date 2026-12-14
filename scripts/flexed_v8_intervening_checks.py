"""Interrupt the shutter after arrival, before photo custody or release."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from research.flexed_v8 import mobile_execution
from research.flexed_v8.referee import read
from research.flexed_v8.history import digest
from scripts.flexed_v8_many_controls import exercise,Corridor,Respond
from scripts.flexed_v8_diagnostics import write


class Boundary(Exception):
    pass


def failure(h,mode):
    events=[]
    photo=Corridor.photograph
    move=Corridor.move
    respond=Respond.request
    def camera(self):
        if self.active=="D4" and not events:
            events.append("failed-photo-D4")
            raise TimeoutError("controlled shutter")
        if events:
            events.append("next-photo-"+self.active)
            raise Boundary()
        return photo(self)
    def moved(self,k,**kw):
        if events:
            events.append("moved-"+k)
        if mode=="in-flight" and k=="D4" and not events:
            from time import sleep
            sleep(.10)
            events.append("arrived-after-revocation")
        return move(self,k,**kw)
    def response(self,prompt,data,images):
        result=respond(self,prompt,data,images)
        if data["geometry"]["station"]=="D3":
            if mode=="raise":
                raise TimeoutError("controlled unavailable response")
            if mode=="repeat":
                result["action"]=dict(type="observe")
        return result
    outcome="unexpected"
    with patch.object(Corridor,"photograph",camera),patch.object(Corridor,"move",moved),patch.object(Respond,"request",response):
        try:
            exercise(h,(1,3,4,6),3,"flexed","late-revoke" if mode in ("revoke","in-flight") else "allow",
                 omitted=("D3",) if mode=="missing" else (),delay=.06)
        except Boundary:
            outcome="next-photo-boundary"
        except TimeoutError as exc:
            if str(exc)!="controlled unavailable response":
                raise
            outcome="service-error"
    first="arrived-after-revocation" if mode=="in-flight" else "failed-photo-D4"
    return dict(case=mode,events=events,outcome=outcome,restored=events[:2]==[first,"moved-D3"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    a=p.parse_args()
    h=read(a.prior)
    cases=[failure(h,mode) for mode in ("missing","revoke","repeat","raise","in-flight")]
    write(a.out,dict(rows=cases,code=digest(Path(mobile_execution.__file__)),test=digest(Path(__file__)),
                  scope="Interrupted observation. Stop before next camera. No completed trials."))
    for row in cases:
        print(row)
