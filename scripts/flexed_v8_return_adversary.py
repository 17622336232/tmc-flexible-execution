"""Adverse receipts at the last outer service. No simulator, no model call.

Use the actual runtime's observed-waypoint selector on a synthetic directed
map. Count physical legs and bill the declared top cost of each one.
"""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from research.flexed_v8.arrival import via_observed
from research.flexed_v8.history import digest
from research.flexed_v8 import pending_survey
from scripts import flexed_v8_sweep_lab as lab
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_repair_loop import HISTORY


class Directed(lab.Row):
    def __init__(self,root):
        super().__init__(root)
        self.platform.check_goal=self.query

    def query(self,xy):
        key=next(k for k,p in self.goals.items() if p==xy)
        u=self.active
        if (u=="H" or key=="H" or u==key or
                key.startswith("S") and (abs(int(key[1:])-int(u[1:]))<=1 or (u,key)==("S6","S4")) or
                key.startswith("D") and key[1:]==u[1:]):
            return
        error=ValueError("Directed test map")
        error.code="goal_unobserved"
        error.evidence={"map_query_reason":"not_known_free"}
        raise error

    def follow(self,key,pose):
        self.query(pose)
        self.route.append(key)
        self.active=key.split("-")[-1]
        return pose

    def move(self,k,*,single=False,waypoint=None):
        if waypoint is not None:
            if not single or self.visited.get(k)!=waypoint:
                raise ValueError("Not a previously observed waypoint")
            self.follow("via-"+k,waypoint)
            return
        if not single and k!="H":
            via_observed(self.goals[self.active],self.goals[k],self.visited,self.query,
                         self.follow,lambda *a,**kw:None)
        self.follow(k,self.goals[k])
        if k.startswith("S"):
            self.visited[k]=self.goals[k]


class Change(lab.Respond):
    """Only alter a currently released destination, never invent a field."""
    def request(self,prompt,data,images):
        station=data["geometry"]["station"]
        self.delay=.064 if station=="S6" and "S6" not in self.tried else 0.
        first="S6" not in self.tried
        result=super().request(prompt,data,images)
        if (station=="S6" and self.behavior in ("D3","D1") and
               (first or "S6" not in self.done) and self.behavior not in self.done):
            result["action"]=dict(type="move",goal=self.behavior)
        if (station.startswith("D") and self.behavior=="other-on-loss" and station not in self.done):
            for k in ("D1","D3","D6"):
                if self.done.get("S"+k[1:]) is True and k not in self.done and k!=station:
                    result["action"]=dict(type="move",goal=k)
                    break
        return result


def exercise(last,count,request,*,method="flexed",policy=None,missing=()):
    support=[dict(count=6,known_positive=2,outstanding=2,n=3,group=str(i),
                  duration=7.,response="use") for i in range(7)]
    history=dict(HISTORY,final_survey_returns=support)
    with patch.object(lab,"Respond",Change):
        result=lab.trial(history,(True,False,True,False,False,last),("S6",)*count+tuple(missing),
                    method=method,enabled=False,behavior=request,flight_type=Directed,
                    survey_transit=True,pair_survey=False,pair_details=False,compute_ms=125,
                    **(policy or {}))
    rec=result["transfers"]
    decision=next((e for e in rec if e["event"]=="survey-transfer-choice"),{})
    active=any(e["event"]=="survey-transfer-start" for e in rec)
    path=result["order"][result["order"].index("S6")+1:]
    measured=9*sum(k!="H" for k in path)+22
    cap=decision.get("proof",{}).get("motion")
    asked=[items[0] for items in result["questions"]]
    return dict(last=last,losses=count,omitted=list(missing),request=request,active=active,completed=result["complete"],
            controls=[e["event"] for e in rec],calls=result["dispatches"],route=path,questions=asked[5:],
            booked_motion=cap,charged_motion=measured,over_budget=active and measured>cap,
            local_repair=asked[5:6+count]==["S6"]*(count+1))


def study(details=False):
    cases=[exercise(flag,count,k) for k in ("follow","D3","D1") for flag in (False,True)
           for count in range(4)]
    if details:
        from itertools import combinations_with_replacement
        cases=[exercise(flag,0,'other-on-loss',missing=lost) for flag in (False,True)
               for n in range(1,4) for lost in combinations_with_replacement(('D3','D1')+(('D6',) if flag else ()),n)]
    return dict(inputs={str(p):digest(p) for p in (Path(__file__),Path(lab.__file__),
                    Path(lab.control.__file__),Path(pending_survey.__file__))},
            scope="Synthetic receipts, measured number of directed legs at declared upper bounds, no model time.",
            cases=cases,complete=sum(r["completed"] for r in cases),
            outside=sum(r["over_budget"] for r in cases),
            moved=sum(r["active"] for r in cases),local=sum(r["local_repair"] for r in cases))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--details",action="store_true")
    args=p.parse_args()
    if args.out.exists():
        p.error("Existing file")
    value=study(args.details)
    write(args.out,value)
    print({k:value[k] for k in ("complete","outside","moved","local")})
    print(value["cases"][13])
