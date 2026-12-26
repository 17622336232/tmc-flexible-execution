"""Matched controlled intervention on exactly one open singleton judgment.

Choices are forced only in this emulator. No authorization, sensor response,
future window or action completion is synthesized for the live selector.
On an unsupported step every arm keeps its fallback. After the current
window the original execution loop resumes with the true partial ledger.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from research.flexed_v8 import material_execution
from research.flexed_v8.conditional_choice import candidates,select
from research.flexed_v8.dual_sensor import opposite
from scripts.flexed_v8_calibrated_follow import TASKS,clocks,masks
from scripts.flexed_v8_width_support import (calibrated,study,entry,prior,Calendar,replay,DEPLOY,snapshots,save_table)
from scripts.flexed_v8_scalar_control import Camera,PHASES
from scripts.flexed_v8_preference_control import observed

POSITIONS=("S1","S2","S3")
POLICIES=("current","wait","local","continue","forward")
REGIMES=("short","ordinary","long","no-window")


def primary_tape(times):
    """Every real interval belongs to the named primary role even after a detour."""
    class Tape(Camera):
        dispatching=()
        def request(self,prompt,data,images):
            self.dispatching=tuple(q["view"] for q in data.get("question_photos",()))
            try:
                return super().request(prompt,data,images)
            finally:
                self.dispatching=()

        def slot(self):
            pack=getattr(self.dispatch_signal,"sites",self.dispatching)
            former=self.periods
            if self.calls!=1 and (len(pack)!=1 or pack[0][0] not in "SD"):
                raise ValueError("Only one actual question at a time")
            if self.calls>1 and pack[0].startswith("S"):
                self.periods=times[int(pack[0][1])-1]+former[2:]
            try:
                return super().slot()
            finally:
                self.periods=former
    return Tape


def perturb(site,variant,log):
    """Isolate the first-leg effect without bypassing the all-branch proof."""
    if site not in POSITIONS+("S4",) or variant not in POLICIES:
        raise ValueError("Unregistered local intervention")
    def quote(plan,known,later,frame,schema,costs,options,age,allowed,*,stored=(),until=None,remote=None):
        record=select(plan,known,later,frame,schema,costs,options,age,allowed,
                      stored=stored,until=until,remote=remote)
        group=plan.next(known,later)
        if group!=(site,) or remote is not None:
            return record
        log.append((record["selected"],tuple(stored)))
        if variant=="current" or record.get("why")=="calculation-limit":
            return record
        tours=tuple(plan.route(known,w,later) for w in plan.active_bits(known))
        if not record["checks"].get("W"+("-defer" if later else ""),{}).get("ok"):
            return record
        opts=candidates(plan,group,known,tours,allowed,frame.at,later,stored,options)
        feasible={v.label:v for v in opts if record["checks"].get(v.label,{}).get("ok")}
        following=plan.order[plan.order.index(site)+1:]
        expected=following[0] if following else next((d for d in plan.follow
                 if d not in known and known.get(opposite(d)) is True),None)
        def match(program):
            if stored:
                return (variant=="continue" and program.mode=="G" and not program.follow
                        and program.later==later and program.visits==(expected,))
            if variant in ("local","continue"):
                two=variant=="continue" and expected is not None
                visits=(opposite(site),)+((expected,) if two else ())
                return program.mode==("P+G" if two else "P") and program.visits==visits
            if variant=="forward":
                if not following:
                    prefer=any(p.released_first and p.visits==(expected,) for p in feasible.values())
                    return (program.mode=="G" and program.visits==(expected,)
                            and program.released_first==prefer and program.later==later)
                return (program.mode=="G" and program.visits==(expected,) and program.later
                        and (bool(program.follow) if not later and plan.follow_open else not program.follow))
            return False
        matches=[p for p in feasible.values() if match(p)]
        if len(matches)>1:
            raise ValueError("Ambiguous test")
        for k in ("target","proof","visits","return_order"):
            record.pop(k,None)
        if not matches:
            return dict(record,selected="W",delayed=later,why="hold-at-this-window")
        v,=matches
        return dict(record,selected=v.label,delayed=v.later,why="experiment-only",
                    target=v.visits[0],visits=v.visits,return_order=v.follow,proof=record["checks"][v.label])
    return quote


def evidence(log,cam,site):
    data=observed(log,cam)
    if any(w!=1 for w in cam.widths):
        raise ValueError("Intervention changed a query width")
    moves=[e for e in log if e["event"]=="advance"]
    services={q[0]:i+2 for i,q in enumerate(cam.asked)}
    if len(services)!=len(cam.asked) or set(services)!=set(cam.final_exposures):
        raise ValueError("Unmatched final report")
    service=services[site]
    actions=[e for e in moves if e["step"]==service]
    photos=[e for e in log if e["event"]=="advance-photo" and e["step"]==service
            and e["site"]==opposite(site) and e["received"]<cam.ends[service]]
    used=sum(int(cam.final_exposures.get(v["site"])==v["exposure"]) for v in photos)
    if used and (cam.starts[services[opposite(site)]]<cam.accepted[site] or not actions):
        raise ValueError("Did not wait for the actual release")
    first=actions[0]["site"] if actions else ""
    previous=len([x for x in log if x.get("event")=="completed-primary-service"])
    for e in log:
        if e.get("event")=="completed-primary-service":
            j=e["step"]
            if (not cam.starts[j]<cam.ends[j]<=e["t"] or
                    abs(e["residual"]-(cam.ends[j]-cam.starts[j]-cam.submissions[j]))>1.e-6):
                raise ValueError("Observation clock includes a later flight")
    return dict(question_order=data["ordered_questions"],reported=data["adopted"],first=first,
            second=actions[1]["site"] if len(actions)==2 else "",primary=service,
            primary_at=round(cam.starts[service],6),started=bool(actions),local_shot=len(photos),
            adopted=used,early=data["early_pictures"],timely=data["timely"],wasted=data["wasted"],
            past_clocks=previous,
            decisions=[(e["step"],e.get("selected"),round(e["t"],6),e.get("site"),
                        round(e.get("time_factor",1.),5))
                     for e in log if e.get("event") in ("selection","advance","advance-photo")
                     and e.get("step") and e["step"]<=service and e["t"]<cam.ends[service]])


def mission(n,bits,phase,h,platform,site="S1",variant="current",*,tape=None,extra=None,
            monitor=None,model=None,offer=None):
    scene=study(n)["transfer"]["scene"]
    cal=Calendar(platform,scene)
    stamp={}
    action=[] if variant!="current" else None
    def inspect(log,cam):
        stamp.update(evidence(log,cam,site))
        if monitor:
            monitor(log,cam)
    options=dict(DEPLOY,disable_grouping=True)
    if extra:
        options.update(extra)
    if offer is None:
        offer=entry(n,"flexed",protocol=study)
    sensor=primary_tape(tape) if tape is not None else Camera
    if model:
        sensor=model(sensor)
    callback=perturb(site,variant,action) if action is not None else select
    with patch.object(material_execution,"select",callback):
        outcome=replay(n,bits,phase,"frozen-flexed",offer,h,cal,experiment=options,watch=inspect,clock_class=sensor)
    return dict(group=n,mask="".join(str(int(u)) for u in bits),phase=phase,site=site,method=variant,
                legs=cal.legs,asked=action,sparse=cal.stats["sparse"],formula=cal.stats["fallbacks"],
                denied=cal.stats["map_denials"],**outcome,**stamp)


def designs(coverage=False):
    if coverage:
        for n,phase in product(TASKS,("ordinary","long")):
            yield n,phase,phase,None
        return
    for n,i,t,why in clocks():
        if t is not None:
            yield n,"record-%d"%i,"ordinary",t
    for n,phase in product(TASKS,REGIMES):
        yield n,phase,phase,None


def run(platform,coverage=False,*,measured=False):
    bank=dict(snapshots())["before-second"]
    for n,clock,phase,tape in designs(coverage):
        h=prior(n-7,bank)
        for mask in masks(n-7):
            # Unchanged method is run once per condition. All three
            # decision points can be read from the same execution.
            original={}
            def capture(log,cam):
                for site in POSITIONS:
                    original[site]=evidence(log,cam,site)
            opt=dict(local_reduction=measured)
            base=mission(n,mask,phase,h,platform,tape=tape,monitor=capture,extra=opt)
            for site in POSITIONS:
                yield dict(base,clock=clock,site=site,**original[site])
                for v in POLICIES[1:]:
                    yield dict(clock=clock,**mission(n,mask,phase,h,platform,site,v,tape=tape,extra=opt))
        print("verified",n,clock,flush=True)


def checks(data,coverage=False,*,paired_cpu=False):
    want={(n,c,"".join(str(int(x)) for x in b),k,a) for n,c,p,_ in designs(coverage)
          for b,k,a in product(masks(n-7),POSITIONS,POLICIES)}
    book={(r["group"],r["clock"],r["mask"],r["site"],r["method"]):r for r in data}
    if len(book)!=len(data) or set(book)!=want:
        raise ValueError("Missing or duplicate panel")
    times={}
    for (n,c,m,k,a),r in book.items():
        key=(n,c,m[:int(k[1])-1],k,a)
        if times.setdefault(key,r["decisions"])!=r["decisions"]:
            raise ValueError("A later field changed a pre-return action %r"%(key,))
        baseline=book[n,c,m,k,"current"]
        if (r["calls"]!=baseline["calls"] or not r["complete"] or not r["calls"]<=14
                or not r["travel"]<=240 or r["elapsed"]>720
                or r["primary_at"]!=baseline["primary_at"]
                or r["expired"] and not (paired_cpu and r.get("paired_clock"))
                or set(r["question_order"].split())!=set(baseline["question_order"].split())
                or r["adopted"]>int(m[int(k[1])-1])):
            raise ValueError("Width, intervention clock, budget, deadline or coverage mismatch: %r"%(key,))
    return book


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("tape",type=Path)
    p.add_argument("--coverage",action="store_true")
    p.add_argument("--measured",action="store_true")
    p.add_argument("--read",action="store_true")
    opt=p.parse_args()
    if not opt.read:
        platform=calibrated()
        if opt.measured:
            from scripts.flexed_v8_window_clocks import platform as extended
            platform=extended()
        with opt.tape.open("x",encoding="utf-8") as stream:
            for r in run(platform,opt.coverage,measured=opt.measured):
                print(json.dumps(dict(r,extended=opt.measured),allow_nan=False),file=stream)
    records=[json.loads(l) for l in opt.tape.read_text().splitlines()]
    if any(v.get("extended",False)!=opt.measured for v in records):
        raise ValueError("Different physical instrument")
    checked=checks(records,opt.coverage)
    if opt.measured:
        from scripts.flexed_v8_connector_clocks import required
        from scripts.flexed_v8_window_clocks import platform as extended
        if required(records,extended()) or any(v["formula"] or v["sparse"] for v in records):
            raise ValueError("Sparse or unsupported intervention steps")
    print(len(checked),sum(int(v["formula"]>0) for v in records))
