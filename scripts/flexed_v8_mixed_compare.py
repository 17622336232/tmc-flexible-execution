"""Exercise mixed-role work inside the shared robot interpreter.

An absent mixed-camera panel always retains the current mission. Experimental
controls only change the choice among *already certified* operations. They
cannot populate the receiver, expose ground truth or initiate a model job.
"""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import json

from research.flexed_v8 import mixed_work
from research.flexed_v8.conditional_choice import select as normal
from research.flexed_v8.history import digest
from research.flexed_v8.paired_support import supported
from scripts.flexed_v8_live_slots import (GROUPS,PHASES,controls,mission,sources,entry,study,
                                         Camera,snapshots,augmented)
from scripts.flexed_v8_terminal_window import (cameras,Routes,ENABLE,shares,verified,design,save,lines)
from scripts.flexed_v8_width_control import paper,engine
from scripts.flexed_v8_program_control import Instrument
from scripts.flexed_v8_reverse_control import tree_order,script_order

LOCK="d6b60c6400cf45bf275c2cd67987e4d43aa70e0c254f37420e20d2beeb2a06fb"
PAPERS=("srdrone","typefly")
METHODS=("standard","automatic","due","last","local")
ALL=PAPERS+METHODS


def prepare():
    if digest(Path("docs/FLEXED_V8_MIXED_PROTOCOL.md"))!=LOCK:
        raise ValueError("Changed analysis definition")
    book=cameras()
    bank={k:[v for v in book[k] if v["field"]=="asset_id"] for k in ("series","detail","services")}
    profiles=supported(bank,4)
    if len(profiles)!=1 or len(bank["detail"])!=4:
        raise ValueError("No admitted secondary signature")
    opt=dict(scalar_camera=True,scalar_shapes=profiles,measured_details=True,
             check_pair_window=True,row_material=True,staged_quotes=True,
             paired_follow_window=True,second_visit=True,count_matched_tail=True,
             worst_tail_fallback=True,retain_explicit=True,**ENABLE)
    return next(iter(snapshots()))[1],augmented(),bank,opt,list(shares(verified()))


def problem(n,cache):
    early,clocks,bank,opt,stops=cache
    cfg,h,offer,_=sources(n,early,clocks)
    programs={m:entry(n,m,protocol=study) for m in PAPERS}
    for name,fn in zip(PAPERS,(tree_order,script_order)):
        variant=fn(programs[name])
        if variant is not None:
            programs["reverse-"+name]=variant
    return (cfg,dict(h,scalar_bank=bank),offer,clocks),stops,opt,programs


def control(kind):
    """Preserve the reference when no independent or released job is available."""
    def decide(work,choices):
        p=work.plan
        ready=work.book.facts
        necessary=[g for g in choices if all(q.startswith("S") or ready.get("S"+q[1:]) is True for q in g)]
        unfinished=[k for k in p.order if k not in ready]
        take=necessary
        if kind=="front":
            take=[g for g in necessary if all(k.startswith("S") for k in g)]
        if not take and (kind=="local" or kind=="last" and len(unfinished)==1):
            take=list(choices)
        return ((max(take,key=len),"conditional-control",{}) if take else ((),"no-mandatory-pair",{}))
    return decide


def first_photo(p,f,l,w,s,c,o,age,allowed,*,stored=(),until=None,remote=None):
    # A matched strong prefetch control for unrestricted identity search.
    # The ordinary fixed-priority ablation enumerates a permitted P before G.
    opts=dict(o,disable_experience=True,disable_second_leg=True) if (
        p.named and not stored and w.at in p.order) else o
    return normal(p,f,l,w,s,c,opts,age,allowed,stored=stored,until=until,remote=remote)


def override_clock(camera,duration,*,pack=False):
    """Single-slot sensitivity only. Keep the same camera and source checks."""
    if duration is None:
        return camera
    class Altered(camera):
        def slot(self):
            group=getattr(self.dispatch_signal,"sites",())
            if len({k[0] for k in group})<=1 and not (pack and 2<=len(group)<=3):
                return super().slot()
            saved,duo=self.periods,self.duo
            try:
                self.duo=(duration,min(1.2,duration))
                self.periods=saved[:2]+self.duo
                return super().slot()
            finally:
                self.periods,self.duo=saved,duo
    return Altered


def execute(params,mask,phase,method,interpreter=None,*,duration=None,extra=None,
            camera=Camera,instrument=Instrument,install=None):
    src,stops,policy,programs=params
    cfg,h,offer,clocks=src
    env=Routes(clocks,cfg["transfer"]["scene"],stops)
    if method in programs:
        def rules(settings):
            ctrl=controls(settings)
            ctrl["policy"]["verify_observation_claims"]=True
            return ctrl
        name=method.split("-")[-1]
        val=paper(int(cfg["id"][-2:]),name,tuple(k=="1" for k in mask),phase,programs[method],
                  interpreter,h,h["scalar_bank"],install=env.install,instrument=instrument,
                  protocol=study,rules=rules)
        return dict(val,thin=env.stats["sparse"],missing=env.stats["fallbacks"],
                    legs=[b for a,b in env.legs],mask=mask,phase=phase)
    record={}
    def setup(stack,robot):
        robot.flight.platform.fixed_until_movement=True
        if method in ("due","local","last","front","bundle"):
            stack.enter_context(patch.object(mixed_work,"select",control(method)))
        if method=="whole-initial":
            from scripts.flexed_v8_split_rehearsal import fixed
            def initial(p,f,s,c,o,scope,*,delayed=False):
                return fixed("all-four",p,f,s,c,o,scope)
            stack.enter_context(patch("research.flexed_v8.paired_choice.first_batch",initial))
        if method=="prefetch":
            stack.enter_context(patch("research.flexed_v8.material_execution.select",first_photo))
        if install:
            install(stack,robot)
    def inspect(body,cam,answer,log,obs):
        quotes=[e for e in log if e.get("stage")=="mixed-offer"]
        chosen=[e for e in quotes if e["selected"]]
        actual=[]
        packed=[]
        packed_s=0.
        start=0
        mixed_s=0.
        groups=[]
        for turn,size in enumerate(cam.widths,2):
            asked=cam.asked[start:start+size]
            start+=size
            names=[k for k,_ in asked]
            groups.append(names)
            if any(q["step"]==turn for q in chosen):
                packed.append((turn,names))
                packed_s+=cam.ends[turn]-cam.starts[turn]
                if any(e["event"]=="advance" and e["step"]==turn for e in log):
                    raise ValueError("Unpriced grouped-service overlap")
            if len({k[0] for k in names})<=1:
                continue
            if any(cam.env.frames[cam.final_exposures[k]]["received"]>cam.starts[turn] for k in names):
                raise ValueError("Unexposed frame")
            if not getattr(cam.schema,"pair_sources",False):
                for key in names:
                    if key.startswith("D"):
                        prior="S"+key[1:]
                        if (prior in names or prior not in cam.accepted or
                                cam.accepted[prior]>cam.env.frames[cam.final_exposures[key]]["camera_begin"] or
                                cam.accepted[prior]>cam.starts[turn]):
                            raise ValueError("Primary not accepted before secondary")
            if any(e["event"]=="advance" and e["step"]==turn for e in log):
                raise ValueError("Unpriced mixed-service overlap")
            actual.append((turn,names))
            mixed_s+=cam.ends[turn]-cam.starts[turn]
        if ([(e["step"],e["selected"]) for e in chosen]!=packed or
                [v for v in packed if len({k[0] for k in v[1]})>1]!=actual or
                any(not e["proof"]["ok"] or not e["reference"]["ok"] for e in chosen)
                or env.open or len(cam.final_exposures)!=len(answer["records"])
                or cam.calls!=1+len(groups)):
            raise ValueError("A proposal was not actually executed and delivered")
        record.update(mixed=len(actual),mixed_s=mixed_s,offers=len(quotes),asked=groups,
                  lookups=[(e["step"],e["stage"],e.get("at"),e.get("visible",[]),
                         e.get("alternatives",[]),e["selected"]) for e in log
                         if e.get("stage") in ("mixed-offer","bundle-check")],
                  packed=len(packed),packed_s=packed_s,packets=[g for j,g in packed],
                  checks_ms=1000*sum(e["compute_s"] for e in log
                               if e.get("stage") in ("mixed-offer","bundle-check")),
                  mixed_questions=[g for j,g in actual],supported=sum(
                  e.get("why")=="paired-suffix" for e in chosen),
                  decisions=[(e["step"],e["at"],e["visible"],e["alternatives"],e["selected"]) for e in quotes])
    flags=dict(policy,mixed_observations=method not in ("standard","prefetch","whole","whole-initial"))
    if method in ("front","bundle"):
        flags["pack_remaining"]=True
    flags.update(extra or {})
    result=mission(*src,mask,phase,flags=flags,route_calendar=env,setup_control=setup,
                   impose=method=="whole",inspect=inspect,
                   calendar_class=override_clock(camera,duration,pack=flags.get("pack_remaining")))
    return dict(record,**result)


def jobs(params,masks):
    names=tuple(params[3])+METHODS
    if getattr(controls(params[0][0])["inspection"],"single_target",False):
        names+=("prefetch",)
    for j,(m,p) in enumerate(product(sorted(set(masks)),PHASES)):
        for i in range(len(names)):
            yield m,p,names[(i+j)%len(names)]


def run(path):
    inputs=prepare()
    distribution=design()
    interp=engine()
    try:
        with path.open("x") as out:
            for n in GROUPS:
                p=problem(n,inputs)
                for mask,phase,arm in jobs(p,distribution[n]):
                    try:
                        r=execute(p,mask,phase,arm,interp)
                    except (ValueError,RuntimeError,KeyError,AssertionError) as exc:
                        # Always retain unsupported positions. Never turn
                        # them into successes by excluding their masks.
                        r=dict(mask=mask,phase=phase,complete=False,error=type(exc).__name__,message=str(exc)[:220])
                    print(json.dumps(dict(task=n,arm=arm,**r),allow_nan=False),file=out,flush=True)
                print("recorded",n,flush=True)
    finally:
        interp.close()
