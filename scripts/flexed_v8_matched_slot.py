"""Non-enrolling duration sensitivity, with the two original program engines.

Only the virtual clock on S questions changes. No evaluation answers are
replayed. The controller, camera permissions and earlier training histories
are left at their original interface. Missing matched clocks are reported
separately, never filled in. The two alternative cuts are explicit controls.
"""
from argparse import ArgumentParser
from contextlib import ExitStack
from itertools import product
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from research.flexed_v8.conditional_choice import Prefix,reserve
from scripts.flexed_v8_program_control import Instrument
from scripts.flexed_v8_width_control import (PHASES,Camera,Calendar,entry,prior,study,controls,replay,
              BANK,read,mission_costs,calibrate,engine,paper)
from scripts.flexed_v8_window_clocks import platform
from scripts.flexed_v8_preference_control import observed
from scripts.flexed_v8_split_rehearsal import fixed,MATCH
from scripts.flexed_v8_slot_audit import frozen,loss_tape
from scripts.flexed_v8_context_measure import save
from research.flexed_v8.service_exposure import survival,partial

ARMS=("srdrone","typefly","previous","joint","cut-wait","cut-advance")
FRONT=("S1","S2","S3","S4")


def scopes(rows):
    return [v for v in rows if v["agree"] and all(v[k]["status"]=="complete"
                   and all(x is not None for x in v[k]["write_s"]) for k in ("each","joint","split"))]


def measured(camera,tape):
    class Wall(camera):
        sites=()
        def request(self,prompt,data,images):
            self.sites=tuple(q["view"] for q in data.get("question_photos",()))
            try:
                return super().request(prompt,data,images)
            finally:
                self.sites=()

        def slot(self):
            sites=getattr(self.dispatch_signal,"sites",self.sites)
            if not sites or not sites[0].startswith("S"):
                return super().slot()
            if sites==FRONT:
                job,i="joint",0
            elif sites==FRONT[:3]:
                job,i="split",0
            elif len(sites)==1 and sites[0] in FRONT:
                job,i="each",FRONT.index(sites[0])
            else:
                raise ValueError("Cannot substitute another image order")
            a=tape[job]["duration"][i]
            b=tape[job]["write_s"][i]
            if not 0<=b<a<=45.:
                raise ValueError("No supported clock")
            old=self.periods
            self.periods=(a,b,a,b)
            try:
                return super().slot()
            finally:
                self.periods=old
    return Wall


def lead(work,frame,known,age,allowed,until):
    """Mandated next S under all signs. Intervene only at a *real* write."""
    p=work.plan
    site=p.order[3]
    if (p.split_at!=3 or not p.advance or not work.delayed or not work.valid() or known
            or work.group!=p.order[:3] or not frame.pending or frame.at!=p.order[2] or
            site not in allowed or not work.book.permits(site) or not work.robot.timing_scope.parallel):
        raise ValueError("Unapproved cut intervention")
    paths={p.route({},w,True) for w in p.active_bits({})}
    if any(len(v)<2 or v[1]!=(site,) for v in paths):
        raise ValueError("Not the same mandatory work across branches")
    proof=reserve(paths,frame,work.robot.flight.goals,work.loop.options,Prefix("G",(site,),True),until=until)
    return dict(selected="G" if proof["ok"] else "W",why="fixed-next-control",proof=proof,
         delayed=True,target=site,visits=(site,),age_from="local-write",elapsed=age)


def candidate(n,bits,phase,arm,h,plan,tape,cal,*,extra=None):
    snapshot={}
    def examine(log,cam):
        obs=observed(log,cam)
        moves=[v for v in log if v["event"]=="advance" and v["step"]==2]
        if arm.startswith("cut-"):
            if cam.widths[:2]!=[3,1] or any(v["site"]!="S4" or
                          not v["local_write"]<=v["t"]<cam.ends[2] for v in moves):
                raise ValueError("Different split performed")
            if arm=="cut-wait" and moves:
                raise ValueError("An unintended intervention")
        if cam.widths[0]!=dict(previous=1,joint=4).get(arm,3):
            raise ValueError("Different primary program")
        snapshot.update(issued=bool(moves),adopted_P=obs["timely"],evidence=obs["adopted"],
                        order=obs["ordered_questions"])
    with ExitStack() as stack:
        if arm=="joint":
            stack.enter_context(patch("research.flexed_v8.paired_choice.first_batch",
                lambda *a,**kw:fixed("all-four",*a)))
        if arm.startswith("cut-"):
            def choose(w,frame,old,t):
                q=fixed("three-one",w.plan,frame,w.book.schema,w.robot.costs,w.loop.options,w.robot.timing_scope)
                return dict(q,compute_s=perf_counter()-t)
            def hold(*args):
                return dict(selected="W",delayed=True,age_from="local-write",why="control-wait")
            stack.enter_context(patch("research.flexed_v8.split_survey.compare",choose))
            stack.enter_context(patch("research.flexed_v8.split_survey.first_move",
                                      lead if arm=="cut-advance" else hold))
        result=replay(n,bits,phase,"frozen-flexed",plan,h,cal,clock_class=measured(Camera,tape),
                      experiment=dict(split_survey=arm.startswith("cut-"),**(extra or {})),watch=examine)
    return dict(result,**snapshot)


def run_cell(n,bits,phase,arm,plans,h,previous,tape,clocks,proc):
    cal=Calendar(clocks,study(n)["transfer"]["scene"])
    if arm in ("srdrone","typefly"):
        result=paper(n,arm,bits,phase,plans[arm],proc,previous,None,protocol=study,rules=controls,
                     install=cal.install,instrument=measured(Instrument,tape))
    else:
        result=candidate(n,bits,phase,arm,h,plans["flexed"],tape,cal)
    if not result["complete"]:
        raise ValueError("Replans cannot be invented")
    if result["travel"]>240. or result["elapsed"]>720. or result["calls"]>14:
        raise ValueError("Out of scope")
    return dict(group=n,mask="".join(str(int(k)) for k in bits),phase=phase,arm=arm,
                legs=cal.legs,sparse=cal.stats["sparse"],miss=cal.stats["fallbacks"],
                tape=tape["block"],**result)


def inputs(n):
    cfg=study(n)
    plans={a:entry(n,a,protocol=study) for a in ("srdrone","typefly","flexed")}
    h=prior(n-7,read(BANK))
    return plans,h,calibrate(cfg,mission_costs(cfg,h),None)


def sample():
    clocks=platform()
    proc=engine()
    try:
        for t in scopes(frozen()):
            n=MATCH[t["field"]]
            args=inputs(n)
            for i,(bits,phase) in enumerate(product(product((False,True),repeat=4),PHASES)):
                for a in ARMS[i%6:]+ARMS[:i%6]:
                    yield run_cell(n,bits,phase,a,*args,t,clocks,proc)
            print("completed simulated panel",t["block"],flush=True)
    finally:
        proc.close()


def validate(rows,panels):
    b={(r["tape"],r["phase"],r["mask"],r["arm"]):r for r in rows}
    required={(t["block"],phase,format(mask,"04b"),a) for t in panels
              for phase,mask,a in product(PHASES,range(16),ARMS)}
    if set(b)!=required or len(b)!=len(rows):
        raise ValueError("Incomplete panel")
    for k,r in b.items():
        if (not r["complete"] or r["travel"]>240. or r["elapsed"]>720. or r["calls"]>14):
            raise ValueError("Incorrect completion")
    return b


def summarise(b,pattern):
    from scripts.flexed_v8_conditioned_programs import observations,targets
    from scripts.flexed_v8_design_support import design
    real,indices=targets(list(observations()))
    real["design"]=design()
    normalized={k[:3] for k in b}
    for task in (82,85):
        def supported(k):
            return not any(b[k+(a,)]["sparse"] or b[k+(a,)]["miss"] for a in ARMS)
        base=sorted(k for k in normalized if b[k+("srdrone",)]["group"]==task)
        for name,masks in [("balanced",[format(i,"04b") for i in range(16)])]+[
               (q,rows[task]) for q,rows in real.items()]:
            keys=[k for k in base for m in masks if k[2]==m]
            subset=[k for k in keys if supported(k)]
            if not subset:
                raise ValueError("No matching physical support")
            for arm in ARMS:
                def avg(fn):
                    return mean(fn(b[k+(arm,)]) for k in subset)
                def cost(r):
                    return r["elapsed"]+.001*r.get("cpu_ms",0.)
                def diff(measure):
                    return mean(cost(b[k+(measure,)])-cost(b[k+(arm,)]) for k in subset)
                def stress(r):
                    return partial(cost(r),survival(pattern,r["calls"])["cyclic"]).upper
                yield dict(task=task,frequency=name,arm=arm,cells=len(keys),covered=len(subset),
                        distinct=len(set(subset)),seconds=avg(cost),blocked_s=avg(lambda r:r["wait"]),motion=avg(lambda r:r["travel"]),
                        calls=avg(lambda r:r["calls"]),cycles_s=avg(stress),vs_previous=diff("previous"),
                        vs_tree=diff("srdrone"),vs_script=diff("typefly"),
                        issued=avg(lambda r:r.get("issued",False)),adopted_P=avg(lambda r:r.get("adopted_P",0)),
                        expirations=sum(b[k+(arm,)].get("expired",0) for k in subset))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    a=p.parse_args()
    if not a.read:
        with a.file.open("x",encoding="utf-8") as f:
            for r in sample():
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
    b=validate([json.loads(r) for r in a.file.read_text().splitlines()],scopes(frozen()))
    save(a.prefix,"TASKS",summarise(b,loss_tape()))
    print("positions",len(b),"unsupported",sum(1 for v in b.values() if v["miss"] or v["sparse"]))
