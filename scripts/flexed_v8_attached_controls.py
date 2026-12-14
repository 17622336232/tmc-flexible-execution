"""End-to-end synthetic replies for an already transmitted, authorized pair.

The actor takes its directions from the problematic type of handoff, with
the controller getting no mask or proposed cancellations. Pictures and
follow-up replies are synthetic. Real data supply decision history only.
"""
from argparse import ArgumentParser

from research.flexed_v8 import pending_evidence
from research.flexed_v8.referee import read
from scripts.flexed_v8_same_grant import Corridor
from scripts.flexed_v8_sweep_lab import Respond,trial

from types import SimpleNamespace as Obj
from pathlib import Path
from research.flexed_v8.mobile import Ledger
from research.flexed_v8.intent import Intention
from research.flexed_v8.detail_pair import DetailContinuation
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE


def amend(interrupt):
    sites=tuple("S%d"%i for i in range(1,7))
    l=Ledger(sites,"still")
    l.offer=sites
    for x in sites:
        l.rows[x]=dict(facts={"cracked":x in ("S5","S6")},evidence_image_id=x)
    original=Intention(order=sites,on_owed=True,on_order=True,on_pair=True)
    point=dict(x=0.,y=0.,z=1.05,yaw=0.)
    r=Obj(log=lambda *a,**kw:None,fresh=lambda:True,intent=original,resolve=lambda k:k,
          flight=Obj(goals={"D5":point}),active=lambda:"D5",ledger=l,
          snapshot=lambda:dict(position=point,yaw=point["yaw"]))
    loop=Obj(robot=r,step=6,ledger=l,options=dict(guarded_detail_route=True),
             model=Obj(calls=6,request_budget=Obj(limit=14)))
    work=DetailContinuation()
    raw=dict(action=dict(type="record"))
    work.receipt(loop,raw,sites,"D5",attached=("D6","D5"))
    old=list(work.debt)
    l.rows["D5"]=dict(facts=dict(asset_id="ID-D5"),evidence_image_id="picture5")
    change=dict(sweep=list(sites),detail_if="cracked",finish="H")
    if interrupt!="unchanged":
        change[interrupt]="cancel"
    out=dict(raw,work=change)
    r.intent=original.update(sites,out,l.facts,False)
    loop.step+=1
    loop.model.calls+=1
    got=work.receipt(loop,out,sites,"D5")
    return dict(case=interrupt,debt=old,delegated=r.intent.on_owed and r.intent.on_order,
                action=got["action"],remaining=[v.name for v in l.outstanding],
                may_home=l.permits("H"),may_visit=l.permits("D6"),auto_remaining=list(work.debt))


def revocations():
    return [amend(k) for k in ("unchanged","on_owed","on_order")]

CONFIG=Path("config/flexed_v8_pressure_04.json")


class Camera(Corridor):
    """Use the same name namespace as ordinary onboard observations."""
    def photograph(self):
        origin=super().photograph()
        name="onboard_%04d"%len(self.frames)
        self.frames[name]=self.frames.pop(origin)
        self.geometry[name]=self.geometry.pop(origin)
        (self.root/(origin+".jpg")).rename(self.root/(name+".jpg"))
        return name


def run(h,start,misses=(),*,mode="experience",case="normal",delay=.05,**overrides):
    """A common disagreement on the next position, varied by translation.

    The active model can request a different already released pose. All
    work is still required. No copy of the scenario enters the scheduler.
    """
    if start not in (2,3,4):
        raise ValueError("Need a distinct first stop and three contiguous positions")
    first,center,away=("D%d"%i for i in (start,start+1,start+2))
    class Actor(Respond):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            if case!="no-order":
                self.scope["on_order"]="any_released"

        def request(self,prompt,data,images):
            r=super().request(prompt,data,images)
            here=data["geometry"]["station"]
            if here=="S6" and "D1" not in self.done:
                r["action"]=dict(type="move",goal="D1")
            if here=="D1" and first not in self.done:
                r["action"]=dict(type="move",goal=first)
            if here==first and center not in self.done:
                r["action"]=dict(type="move",goal=center)
                if case=="withdraw":
                    r["work"]=dict(self.scope,on_order="cancel")
            if data.get("pending_details"):
                if case=="immediate" and away not in self.done:
                    r["action"]=dict(type="move",goal=away,immediate=True)
                if case=="cancel-at-reply":
                    r["work"]=dict(self.scope,on_owed="cancel")
            return r

    options=dict(read(CONFIG)["policy"],disable_many_order=True,
                 bind_attached_pair=mode!="ordinary",price_attached_pair=mode!="advance")
    options.update(overrides)
    pattern=tuple(i in (1,start,start+1,start+2) for i in range(1,7))
    r=trial(h,bits=pattern,missed=tuple(center if m=="current" else away for m in misses),
            method="flexed",delay=delay,flight_type=Camera,actor_type=Actor,**options)
    return dict(start=start,mode=mode,case=case,loss=misses,route=r["order"],sends=r["dispatches"],
                questions=r["questions"],advances=r["advances"],decisions=r["later"],
                held=any(row[2]=="await-attached-fields" for row in r["later"]),
                found=[away,center] in r["questions"],complete=r["complete"],records=r["records"],
                actions=r["attached"],peak_ms=max(r["checks"] or [0.]))


def cases(h):
    for start in (2,3,4):
        for misses in ((),("current",),("previous",),("previous","current"),
                       ("current","current","current"),("previous","previous","previous")):
            for mode in ("advance","experience"):
                yield run(h,start,misses,mode=mode)
        yield run(h,start,mode="ordinary")
    for k in ("no-order","withdraw","immediate","cancel-at-reply"):
        yield run(h,4,("previous",),case=k)
    yield run(h,4,case="higher-risk",attached_extra_risk=.01)
    yield run(dict(h,released_detail_pairs=[]),4,case="no-paired-prior")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--prior",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    if args.out.exists():
        p.error("Existing controls")
    data,errors=[],[]
    try:
        for item in cases(read(args.prior)):
            data.append(item)
    except Exception as exc:
        errors.append(dict(kind=type(exc).__name__,position=len(data),detail=str(exc)[:120]))
        raise
    finally:
        write(args.out,dict(revocations=revocations(),rows=data,errors=errors,history=digest(args.prior),
              program=digest(Path(__file__)),policy=digest(Path(pending_evidence.__file__)),
              scope="Original decision pipeline with synthetic execution. No task-time or accuracy scores."))
        print(len(data),"completed",sum(r["complete"] for r in data),"discovered",sum(r["found"] for r in data),
              "held",sum(r["held"] for r in data),errors)
