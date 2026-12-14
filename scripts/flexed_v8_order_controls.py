"""Counterfactual control inputs only. Exercise the same autonomous loop."""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_sweep_lab import Respond,trial

class Grant(Respond):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        if self.behavior!="missing":
            self.scope.update(on_order="any_released")

    def request(self,prompt,data,images):
        old=len(self.done)
        result=super().request(prompt,data,images)
        if old<6 and len(self.done)==6 and all(k.startswith("S") for k in self.done):
            pending=["D"+k[1:] for k,v in self.done.items() if v is True]
            if len(pending)==2:
                # A deliberately adverse suggestion, not a model estimate.
                result["action"]=dict(type="move",goal=min(pending))
                if self.behavior=="withdraw":
                    result["work"]=dict(self.scope,on_order="cancel")
                elif self.behavior=="urgent":
                    result["action"]["immediate"]=True
                elif self.behavior=="pinned":
                    result["work"]=dict(self.scope,sweep=sorted(pending))
        return result


def run(h,left,right,condition,method="flexed",omitted=()):
    behavior={"cancel":"withdraw","immediate":"urgent"}.get(condition,condition)
    flags=read("config/flexed_v8_mobile_15.json")["policy"]
    return trial(h,tuple(i in (left,right) for i in range(1,7)),behavior=behavior,method=method,
              actor_type=Grant,missed=omitted,**dict(flags,released_order=True,sparse_return_stress=True,
              disable_released_order=(condition=="disabled")))


def sweep(h):
    for left,right in combinations(range(1,7),2):
        for behavior in ("allow","missing","cancel","immediate","pinned","disabled"):
            for method in ("flexed","without-history"):
                row=run(h,left,right,behavior,method)
                first=next(k for k in row["order"] if k.startswith("D"))
                if not row["complete"] or (behavior!="allow" and first!="D"+str(left)):
                    raise ValueError(str(row))
                yield dict(row,condition=behavior,changed=first!="D"+str(left))
    for missed in (("D2",),("D6",),("D2","D2","D2"),("D6","D6","D2"),("S2",),("S6",)):
        for method in ("flexed","without-history"):
            row=run(h,2,6,"allow",method,missed)
            first=next(k for k in row["order"] if k.startswith("D"))
            yield dict(row,condition="omission",changed=first=="D6")


def delay_boundary(h,opening=405.75,after=389.75):
    """Simulate the remaining clock at two real controller decision points.

    D6 can only approach D2 via S4. Going back to D6 requires S5 and S6.
    A received omission never unlocks a new reading or removes the debt.
    """
    from time import monotonic
    from unittest.mock import patch
    from scripts.flexed_v8_return_adversary import Directed
    from research.flexed_v8 import mobile_execution as control
    class Corridor(Directed):
        def query(self,xy):
            if self.active=="D6" and xy==self.goals["S4"]:
                return
            if self.active=="S3" and xy==self.goals["D2"]:
                return
            super().query(xy)
    class Account(control.RowRobot):
        def log(self,kind,**info):
            if kind=="receipt" and set(info["remaining"])=={"D6","D2"} and self.active()=="S6":
                self._end=min(self._end,monotonic()+opening)
            super().log(kind,**info)
        def move(self,goal,**kw):
            out=super().move(goal,**kw)
            if self.active()=="D6":
                self._end=min(self._end,monotonic()+after)
            return out
    class Slow(Grant):
        def request(self,prompt,data,images):
            station=data["geometry"]["station"]
            self.delay=.075 if station=="D6" and "D6" not in self.tried else 0.
            reply=super().request(prompt,data,images)
            if station=="S6":
                self.request_budget.limit=self.calls+6
            if station=="D6" and "D6" not in self.done and "D2" not in self.done:
                reply["action"]=dict(type="move",goal="D2")
            return reply
    config=read("config/flexed_v8_mobile_15.json")["policy"]
    with patch.object(control,"RowRobot",Account):
        return trial(h,(False,True,False,False,False,True),behavior="allow",method="without-history",
            actor_type=Slow,flight_type=Corridor,missed=("D6",)*3,
            **dict(config,released_order=True,sparse_return_stress=True,compute_ms=125))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    rows=list(sweep(read(args.prior)))
    print(Counter((v["method"],v["condition"],v["changed"],v["complete"]) for v in rows))
    boundary=[delay_boundary(read(args.prior),*spec) for spec in
                 ((405.,389.75),(405.75,389.75),(600.,550.))]
    print([(v["complete"],[e["event"] for e in v["transits"]]) for v in boundary])
    write(args.out,dict(boundary=boundary,code=digest(Path(__file__)),prior=digest(args.prior),rows=rows,
          purpose="Synthetic control replies only. No flight or timing claim."))
