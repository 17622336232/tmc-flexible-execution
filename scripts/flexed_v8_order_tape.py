"""Matched question programs using sealed service tapes and public movement clocks."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from itertools import product
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from scripts.flexed_v8_order_receipts import (reconstruct,comparisons,config,root,
                     digest,lines,ARMS,SITES,study,controls,canonical)
from scripts.flexed_v8_program_order import entry,engine,filled,problem,execute,Instrument
from scripts.flexed_v8_stage_control import prior,trial
from scripts.flexed_v8_material_protocol import mission_costs
from scripts.flexed_v8_mixed_compare import Camera,Routes
from scripts.flexed_v8_live_slots import mission
from research.flexed_v8.conditional_choice import Prefix,reserve,candidates
from research.flexed_v8 import material_execution as controller,paired_choice
from research.flexed_v8.program_evidence import release

LOCK="5faaeae489d6f3cf3ac00dd14d090de344ee8778aade5aaea85c1b8a12c77fc1"
ARMS2=("native","wait","photo","advance","learned")


def feed(base,facts,slots,trace):
    """Only the camera sees the clock and only returns admitted readings."""
    class Recorded(base):
        def slot(self):
            if self.calls==1:
                return super().slot()
            if not 2<=self.calls<=1+len(slots):
                raise ValueError("out-of-program")
            s=slots[self.calls-2]
            width=getattr(self.dispatch_signal,"width",1)
            if width!=s.width:
                raise ValueError("different-width")
            self.starts[self.calls]=self.env.now
            self.submissions[self.calls]=s.sent-s.start+s.pre
            self.wall_seconds+=s.cost+s.pre
            end=self.env.now+s.cost+s.pre
            self.ends[self.calls]=end
            self.env.spans.append((self.env.now,end,"model",self.calls))
            return end

        def observation(self,k):
            return {self.schema.name(k):facts[k]}

        def request(self,prompt,data,images):
            j=len(trace)
            asks=data.get("question_photos",[])
            if j>=len(slots) or slots[j].views!=tuple(v["view"] for v in asks):
                raise ValueError("unobserved-query-order")
            if (not asks or data.get("current_image_id")!=asks[-1]["image_id"] or
                    data["geometry"]["station"]!=asks[-1]["view"]):
                raise ValueError("different-attachment-role")
            records=[(r["object_id"],r["facts"]) for r in data.get("records",[])]
            expected=[(k,self.observation(k)) for q in slots[:j] for k in q.views]
            if canonical(records)!=canonical(expected):
                raise ValueError("different-visible-context")
            result=super().request(prompt,data,images)
            if self.env.now+1.e-7<self.ends[self.calls]:
                raise ValueError("unreturned-observation")
            trace.append(list(slots[j].views))
            return result

        def required(self,delivered,records):
            if (trace!=[list(s.views) for s in slots] or self.calls!=len(slots)+1 or
                 set(delivered)!=set(facts) or len(delivered)!=len(records)):
                raise ValueError("incomplete-matched-program")
            return super().required(delivered,records)
    return Recorded


def initial(role):
    def decide(plan,frame,schema,costs,opt,scope,*,delayed=False):
        start=perf_counter()
        until=start+opt["compute_ms"]*.001
        wide=role.startswith("batch")
        follow=tuple("D"+k[1:] for k in (plan.order[::-1] if role.endswith("desc") else plan.order))
        if (plan.order!=SITES or plan.named or plan.combine_follow or plan.batch or plan.priority or
             delayed or wide and (not plan.delay or not scope.defer or not scope.combine
                         or follow!=plan.follow and not plan.follow_open)):
            raise ValueError("not-a-permitted-order")
        active=replace(plan,batch=wide,follow=follow if wide else plan.follow)
        checks=[]
        available=replace(frame,seconds=frame.seconds-.001*opt["compute_ms"])
        for p in (plan,active):
            routes={p.route({},z,False) for z in p.active_bits({})}
            checks.append(reserve(routes,available,costs.goals,opt,until=until))
        if not all(c["ok"] for c in checks) or perf_counter()>=until:
            raise ValueError("no-joint-coverage")
        return dict(selected="together" if wide else "each",preferred="each",
                changed=wide,reference=checks[0],proof=checks[1],return_order=active.follow,
                why="held-reading-program",compute_s=perf_counter()-start)
    return decide


def predetermined(arm):
    def choose(plan,known,later,frame,schema,costs,opt,age,allowed,*,stored=(),until=None,remote=None):
        q=plan.next(known,later)
        paths={plan.route(known,z,later) for z in plan.active_bits(known)}
        ref=reserve(paths,frame,costs.goals,opt,stored=stored,until=until)
        result=dict(selected="W",delayed=later,why="held-wait",proof=ref,alternatives=[])
        if (not ref["ok"] or arm=="wait" or stored or remote is not None):
            return result
        moves=candidates(plan,q,known,paths,allowed,frame.at,later,stored,opt)
        mode="P" if arm=="photo" and q[-1] in plan.order else "G"
        choices=[v for v in moves if v.mode==mode and v.later==later and not v.follow
                                     and len(v.visits)==1]
        result["alternatives"]=[v.label for v in moves]
        if len(choices)!=1:
            return result
        offer,=choices
        proof=reserve(paths,frame,costs.goals,opt,offer,stored,until=until)
        if not proof["ok"] or perf_counter()>=until:
            return result
        return dict(result,selected=offer.label,target=offer.visits[0],proof=proof,
                         visits=offer.visits,why="held-authorized")
    return choose


@lru_cache(None)
def earlier(group):
    # Only use the observation bank registered before the earliest member
    # of each mission family. The current template supplies the contract.
    return mission_costs(trial(group),prior(group,dict(series=[])))


def prepare(home):
    if digest(Path("docs/FLEXED_V8_ORDER_CLOCK_PROTOCOL.md"))!=LOCK:
        raise ValueError("Different comparison")
    roles,costs,local=reconstruct(home)
    pairs=[v for v in comparisons(roles,costs,local) if v["why"]=="matched"]
    common=filled()
    plans={}
    jobs=[]
    for k in sorted({u["template"] for u in pairs}):
        group=min(v["task"] for v in pairs if v["template"]==k)
        src,stops,_,_=problem(k,common)
        cfg,_,offer,clocks=src
        # The modern robot validates the identity-only bank on entry.
        # None of these whole-row comparisons is a named search.
        if getattr(controls(cfg)["inspection"],"single_target",False):
            raise ValueError("Search requires its own timing record")
        plans[k]=(cfg,dict(earlier(group),identity_bank={}),offer,clocks),stops
    for i,p in enumerate(pairs):
        n,k=p["task"],p["template"]
        for a in ARMS[::1 if i%2==0 else -1]:
            for j in range(len(ARMS2)):
                jobs.append((k,n,a,p["tree" if a=="srdrone" else "script"],ARMS2[(i+j)%len(ARMS2)]))
    return plans,local,jobs


def position(plan,data,job,interp,*,onsite=False):
    (cfg,h,ordinary,clocks),stops=plan
    k,n,a,role,arm=job
    facts,tape=data
    spec=controls(cfg)["inspection"]
    visible=release(spec,SITES,facts)
    mask="".join("1" if x in visible else "0" for x in SITES)
    actual=[]
    summary=dict(task=n,template=k,source=a,program=role,control=arm,actual_requests=0,onsite=onsite)
    cal=Routes(clocks,cfg["transfer"]["scene"],stops)
    details={}
    try:
        if arm=="native":
            program=entry(n,a,protocol=config)
            src=(cfg,dict(h,scalar_bank=None),ordinary,clocks)
            model=feed(Instrument,facts,tape,actual)
            result=execute((src,stops,{},{a:program}),mask,"ordinary",a,interp,instrument=model)
        else:
            def setup(stack,robot):
                robot.flight.platform.fixed_until_movement=True
                stack.enter_context(patch.object(paired_choice,"first_batch",initial(role)))
                if arm!="learned":
                    stack.enter_context(patch.object(controller,"select",predetermined(arm)))
            def observe(body,cam,rpt,events,record):
                issued=[e for e in events if e.get("stage") in ("pending","after-shutter")]
                details.update(decisions=[x["selected"] for x in issued],
                      reasons=[x["why"] for x in issued],entitlements=[x.get("alternatives",[]) for x in issued])
                details["onsite_resets"]=sum(x.get("why")=="onsite-required-after-intervening-visit"
                                             for x in events)
                if any(not e.get("proof",{}).get("ok") for e in issued if e["selected"]!="W"):
                    raise ValueError("unproved-departure")
            options=dict(disable_defer=True,disable_second_leg=True,disable_grouping=False,
                      onsite_only=onsite,cover_custody_loss=onsite,
                      staged_quotes=True,verify_remaining=True,retain_explicit=True,
                      require_write=True,use_older_clocks=True,guarded_departure=True)
            result=mission(cfg,h,ordinary,clocks,mask,"ordinary",flags=options,setup_control=setup,
                 route_calendar=cal,inspect=observe,calendar_class=feed(Camera,facts,tape,actual))
        if result["complete"] and (result["thin"] or result["missing"] or not result["legs"]
                   or result["legs"][-1]!="H" or result["calls"]!=1+len(tape)):
            raise ValueError("unsupported-completion")
        if not result["complete"]:
            raise ValueError("controller-handoff")
        stats={name:result.get(name) for name in ("complete","elapsed","wait","overlap","travel","shots",
              "calls","cpu_ms","peak_ms","clipped","P","G","legs","timely","used","cancelled","best_first_s")}
        return dict(summary,**stats,**details,asked=actual)
    except (AssertionError,ValueError,RuntimeError,IndexError,TimeoutError,KeyError) as e:
        return dict(summary,complete=False,error=str(e)[:120],kind=type(e).__name__,asked=actual)


def key(r):
    return tuple(r[k] for k in ("template","task","source","program","control"))


def run(home,path,resume,onsite=False):
    plans,local,schedule=prepare(home)
    done=lines(path) if resume else []
    if [key(v) for v in done]!=schedule[:len(done)] or any(v.get("onsite",False)!=onsite for v in done):
        raise ValueError("Different prefix")
    if len(done)<len(schedule):
        interp=engine()
        try:
            with path.open("a" if resume else "x") as out:
                for job in schedule[len(done):]:
                    r=position(plans[job[0]],local[job[1:3]],job,interp,onsite=onsite)
                    print(json.dumps(r,allow_nan=False),file=out,flush=True)
        finally:
            interp.close()
    rows=lines(path)
    print(len(rows),digest(path),Counter((r["control"],r["complete"]) for r in rows))
    print(Counter(r["error"] for r in rows if not r["complete"]).most_common(10))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("home",type=Path)
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--onsite",action="store_true")
    args=p.parse_args()
    run(args.home,args.path,args.resume,args.onsite)
