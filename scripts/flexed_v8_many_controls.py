"""Autonomous controller tests with synthetic replies and the same stated power.

Take the proposed first target from the chosen legal set only after the last
answer. The archived example is identified separately for diagnosis. The
authorization for a larger set is always a new control intervention.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path

from research.flexed_v8 import many_released,insert_ready
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_same_grant import Corridor
from scripts.flexed_v8_sweep_lab import Respond,trial
from scripts.flexed_v8_packet_controls import DEV


def exercise(h,positive,first,mode="flexed",condition="allow",omitted=(),delay=0.,**kwargs):
    if first not in positive or not 3<=len(set(positive))<=6:
        raise ValueError("Need a permissible initial suggestion")
    class Route(Corridor):
        def query(self,p):
            # Asymmetric local map. The reaching direction is unknown.
            if ((condition=="detour" and self.active=="D6" and p==self.goals["D4"])
                    or (condition=="blocked" and self.active=="D3" and p==self.goals["D4"])):
                exc=ValueError("Not directly established in this direction")
                exc.code="goal_unobserved"
                exc.evidence={"map_query_reason":"not_known_free"}
                raise exc
            return super().query(p)
    class Received(Respond):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            if condition!="no-consent":
                self.scope["on_order"]="any_released"
            self.declared=False

        def request(self,prompt,data,images):
            result=super().request(prompt,data,images)
            here=data["geometry"]["station"]
            if (not self.declared and here=="S6" and
                    all("S%d"%i in self.done for i in range(1,7))):
                self.declared=True
                if self.done.get("S%d"%first) is not True:
                    raise ValueError("Synthetic actor did not obtain a release")
                result["action"]=dict(type="move",goal="D%d"%first)
                if condition=="urgent":
                    result["action"]["immediate"]=True
                elif condition=="revoke":
                    result["work"]=dict(self.scope,on_order="cancel")
                elif condition=="pinned":
                    result["work"]=dict(self.scope,sweep=["D%d"%first])
                elif condition=="cancel-defer":
                    result["work"]=dict(self.scope,on_owed="cancel")
            if condition in ("from-archive","late-revoke","late-immediate","late-cancel","blocked"):
                if here=="D3" and "D1" not in self.done and self.done.get("S1") is True:
                    result["action"]=dict(type="move",goal="D1")
                    if condition=="late-revoke":
                        result["work"]=dict(self.scope,on_order="cancel")
                    if condition=="late-cancel":
                        result["work"]=dict(self.scope,on_owed="cancel")
                    if condition=="late-immediate":
                        result["action"]["immediate"]=True
                if (here=="D1" and "D3" in self.done and "D4" not in self.done and self.done.get("S4") is True):
                    result["action"]=dict(type="move",goal="D4")
            return result
    opt=dict(read(DEV)["policy"],many_order=condition!="legacy",disable_many_order=mode=="disabled",
              insert_ready=mode!="first-only",
              nearest_only=mode=="nearest")
    opt.update(kwargs)
    run=trial(h,bits=tuple(i in positive for i in range(1,7)),behavior=condition,
              method="without-history" if mode=="fewest" else "flexed",
              flight_type=Route,actor_type=Received,missed=omitted,delay=delay,**opt)
    actual=next((k for k in run["order"] if k.startswith("D")),None)
    move="D%d"%first
    choice=next(iter(run["released_orders"]),{})
    return dict(method=mode,mask=run["mask"],initial=move,condition=condition,missed=omitted,
       delayed=bool(delay),actual=actual,changed=bool(actual and actual!=move),complete=run["complete"],
       asks=run["dispatches"],route=run["order"],questions=run["questions"],records=run["records"],
       advances=run["advances"],authorization=bool(choice.get("expanded")),
       insertions=run["intervening"],later=run["later"],
       sensitivities=choice.get("price",{}).get("sensitivities"),
       consulted=choice.get("why"),estimated=choice.get("price",{}).get("gain_s"),
       choice_ms=1000*choice.get("compute_s",0.),peak_ms=max(run["checks"] or [0.]))


def design(h):
    for n in (3,4,5,6):
        for mask in combinations(range(1,7),n):
            for first in mask:
                for mode in ("disabled","nearest","flexed"):
                    yield exercise(h,mask,first,mode)
    sample=(1,3,4,6)
    for c in ("legacy","no-consent","urgent","revoke","pinned","cancel-defer"):
        for m in ("flexed","nearest"):
            yield exercise(h,sample,3,m,condition=c)
    for m in ("disabled","nearest","flexed","fewest","first-only"):
        yield exercise(h,sample,3,m,"from-archive",delay=.048)
    for case in ("late-revoke","late-immediate","late-cancel","blocked","detour"):
        yield exercise(h,sample,3,"flexed",case,delay=.048)
    for lost in (("D3",),("D3","D3","D3"),("D3","D6","D1")):
        yield exercise(h,sample,3,"flexed","from-archive",omitted=lost,delay=.048)
    for lost in (("D6",),("D6","D6","D6"),("D4","D3","D1"),("D1","D1","D1")):
        for m in ("nearest","flexed"):
            yield exercise(h,sample,3,m,omitted=lost,delay=.048)


def mixed(h,policy):
    """Enumerate every three-of-six workload with and without reorder consent."""
    for mask in combinations(range(1,7),3):
        for first in mask:
            for condition in ("allow","no-consent"):
                yield exercise(h,mask,first,condition=condition,**policy)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mixed-config",type=Path)
    args=p.parse_args()
    if args.out.exists():
        p.error("Use a new output")
    rows=[]
    failures=[]
    try:
        h=read(args.prior)
        if args.mixed_config:
            cfg=read(args.mixed_config)
            if (cfg["count"]!=6 or cfg["calibration_cracks"]!=3 or
                    digest(Path(cfg["history"]))!=digest(args.prior)):
                raise ValueError("Mismatched controls or historical input")
            runs=mixed(h,cfg["policy"])
        else:
            runs=design(h)
        for r in runs:
            rows.append(r)
    except Exception as exc:
        failures.append(dict(kind=type(exc).__name__,detail=str(exc)[:200],prefix=len(rows)))
        raise
    finally:
        write(args.out,dict(rows=rows,failures=failures,history=digest(args.prior),
              mixed_config=digest(args.mixed_config) if args.mixed_config else None,
              program=digest(Path(__file__)),policy=digest(Path(many_released.__file__)),insert=digest(Path(insert_ready.__file__)),
              scope="Synthetic actors, simulated poses and original task loop. No model or physical time estimate."))
        print("runs",len(rows),"completed",sum(r["complete"] for r in rows),failures)
        print(Counter((r["method"],r["changed"]) for r in rows if r["condition"]=="allow" and not r["missed"]))
