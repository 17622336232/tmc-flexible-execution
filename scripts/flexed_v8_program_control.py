"""Counterfactual execution of unedited first proposals from the seven cohorts.

New synthetic observations, same permissions and same clocks. No generation,
no retries or claim of online speed. The single-turn original controller
does not issue a branching program, so its real trace remains a separate
endpoint. Never force it to apply a saved move after a changed answer.
"""
from argparse import ArgumentParser
from contextlib import ExitStack
from copy import deepcopy
from itertools import product
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import re
import sys

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import baselines, mobile_baselines, mobile_execution
from research.flexed_v8.history import digest
from research.flexed_v8.reference import MiniSpec,statements,bt_modules
from research.flexed_v8.referee import read,lines
from research.flexed_v8.scalar_history import matched
from research.flexed_v8.schedule import metrics
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_joint_control import NAMES
from scripts.flexed_v8_joint_protocol import BASE,GROUPS,study,BANK
from scripts.flexed_v8_material_ablation import BodyClock
from scripts.flexed_v8_material_protocol import controls
from scripts.flexed_v8_scalar_control import Camera,DUOS,evaluate,PHASES,prior,masks

METHODS=("srdrone","typefly","unchanged","supported-pair")
ORDER_ARMS=("advisory-legacy","advisory-matched")


def entry(n,method,*,protocol=study):
    cfg=protocol(n)
    path=BASE/cfg["id"]
    root=path/method
    reg=path/"registration.json"
    seals=read(root/"digests.json")
    def check(name):
        if digest(root/name)!=seals[name]:
            raise ValueError("Initial plan storage changed")
    check("start.json")
    if read(root/"start.json")["registration"]!=digest(reg) or read(reg)["config"]!=cfg:
        raise ValueError("Unregistered plan")
    check("private/robot/model_calls.jsonl")
    f=lines(root/"private/robot/model_calls.jsonl")[0]
    data=f["input"]
    if (data["authorized_task"]!=cfg["instruction"] or data.get("records") or data.get("question_photos")
            or data["geometry"]["station"]!="H" or f.get("error") or f["model"]!="gpt-6.1-terra"
            or f["reasoning_effort"]!="medium" or len(f["image_sha256"])!=1):
        raise ValueError("Changed first instruction")
    a=f["output"]
    if method=="flexed":
        if not a.get("work") or a.get("records") or a.get("report"):
            raise ValueError("Entry has observation-specific facts")
        return deepcopy(a)
    check("private/robot/baseline.jsonl")
    log=lines(root/"private/robot/baseline.jsonl")
    if method=="srdrone" and set(a)=={"xml"}:
        bt=bt_modules()
        xml=bt.require_valid_bt(a["xml"])
        logged=next(x["xml"] for x in log if x["event"]=="behavior-tree")
        if bt.plan_digest(xml)!=bt.plan_digest(logged):
            raise ValueError("No matching initial behavior tree")
        return bt.parse_xml(xml)[0][0]
    if method!="typefly" or set(a)!={"program"}:
        raise ValueError("Unsupported non-program proposal")
    prog=statements(a["program"],True)
    preview=[x for x in log if x["event"]=="stream-dispatch" and x["t"]<=f["return_monotonic_seconds"]]
    if len(preview)!=1 or prog[0]!=preview[0]["statement"] or preview[0]["t"]<f["dispatched_monotonic_seconds"]:
        raise ValueError("Cannot substantiate the first streamed operation")
    return prog,f["return_monotonic_seconds"]-preview[0]["t"]


class Instrument(Camera):
    """The emulator alone sees the synthetic stimulus and virtual service."""
    def request(self,prompt,data,images):
        if self.dispatch_signal or not data.get("question_photos"):
            raise ValueError("Only the issued measurement is supported in this control")
        self.dispatch_signal=SimpleNamespace(width=len(data["question_photos"]))
        self.calls+=1
        try:
            self.env.now=self.slot()
            return super().request(prompt,data,images)
        finally:
            self.dispatch_signal=None


def script(engine,skills,program,env):
    """Preserve the archived first release time, then interpret the actual branches.

    The full prefix interval, bounded by move + shutter, is hidden before
    the next read. A companion sensitivity gives the entire first leg for
    free up to the full entry duration. No execution credit for unissued text.
    """
    code,lead=program
    phase=code[0]
    match=re.fullmatch(r"(_[0-9]+=)?i\('([SD][1-6])'\);",phase)
    engine.callback=skills.step
    engine.execute("")
    begin=env.now
    if match:
        ok,failed=skills.step("v",[match[2]])
        if not ok or failed:
            return False,0.
        tail=[(match[1] or "")+"p('"+match[2]+"');"]+code[1:]
    elif re.fullmatch(r"v\('[SD][1-6]'\);",phase):
        if engine.execute(phase).get("replan"):
            return False,0.
        tail=code[1:]
    else:
        raise ValueError("No issued physical prefix")
    length=env.now-begin
    if length<lead:
        raise ValueError("First service still active")
    for command in tail:
        result=engine.execute(command)
        if result.get("replan") or skills.submitted:
            break
    return skills.submitted,min(6.,length)-lead


def paper(n,method,bits,profile,program,engine,h,bank,*,install=None,instrument=Instrument,
          protocol=study,rules=controls):
    cfg=protocol(n)
    setup=rules(cfg)
    if bank is not None:
        setup["policy"].update(scalar_camera=True,scalar_shapes=matched(bank,setup["policy"]["min_rows"]))
    with TemporaryDirectory() as tmp,ExitStack() as stack:
        path=Path(tmp)
        env=BodyClock(path,cfg["transfer"]["scene"])
        if install:
            install(env)
        for module in (mobile_execution,mobile_baselines,baselines):
            stack.enter_context(patch.object(module,"monotonic",lambda:env.now))
        cam=instrument(env,setup["inspection"],bits,PHASES[profile],duo=DUOS[profile])
        cam.deadline_monotonic=env.until
        r=mobile_execution.RowRobot(env,dict(h,scalar_bank=bank),setup,path)
        r.update_work=False
        r.bind(cam)
        s=mobile_baselines.MobileSkills(r,cfg["instruction"],path,cam,Timeline(path/"clock.jsonl"),env.start)
        s.capture()
        cam.calls=1
        env.now=cam.slot()
        if method=="srdrone":
            tick,bonus=baselines.tree(program,s),0.
        else:
            env.now-=program[1]
            tick,bonus=script(engine,s,program,env)
        report=s.report()
        if not (tick and s.submitted and env.active=="H" and not r.ledger.conflict and not r.ledger.violations
                and not r.ledger.outstanding and env.now<env.until and env.motion<setup["motion_budget"]):
            return dict(complete=False,reason="needs-fresh-controller",calls=cam.calls,
                        first_width=cam.widths[0] if cam.widths else 0)
        delivered={row["object_id"]:row["evidence_image_id"] for row in report["records"]}
        cam.required(delivered,report["records"])
        if (not all((k,v) in cam.asked for k,v in delivered.items()) or len(delivered)!=len(report["records"])
                or len(set(cam.asked))!=len(cam.asked)):
            raise ValueError("Unproven terminal evidence")
        cost=metrics(env.spans)
        elapsed=env.now-env.start
        if abs(cost["physical_s"]+cost["wait_s"]-elapsed)>1.e-5:
            raise ValueError("Overlap counted twice")
        return dict(complete=True,calls=cam.calls,shots=len(env.frames),first_width=cam.widths[0],
                    wait=round(cost["wait_s"],6),overlap=round(cost["overlap_s"],6),
                    travel=round(env.motion,6),elapsed=round(elapsed,6),best_first_s=round(elapsed-bonus,6))


def candidate(n,arm,bits,profile,offer,h,bank,*,install=None,instrument=Camera,**opts):
    class Frozen(instrument):
        def __init__(self,env,*args,**kwargs):
            if install:
                install(env)
            super().__init__(env,*args,**kwargs)

        def request(self,prompt,data,images):
            if self.calls==0 and not self.dispatch_signal:
                if data.get("authorized_task")!=study(n)["instruction"] or data["geometry"]["station"]!="H":
                    raise ValueError("Incompatible entry authority")
                self.calls=1
                self.env.now=self.slot()
                return deepcopy(offer)
            return super().request(prompt,data,images)
    res=evaluate(n,bits,profile,arm,h,bank,camera_class=Frozen,**opts)
    return dict(complete=True,first_width=4 if res["combined"] else 1,
                best_first_s=res["elapsed"],**{k:res[k] for k in
                    ("elapsed","wait","overlap","travel","calls","shots","P","G","delayed","cpu_ms","expired")})


def blocks(bank):
    python=os.environ.get("FLEXED_PYTHON310") or (sys.executable if sys.version_info>=(3,10)
        else str(Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"))
    engine=MiniSpec(None,python)
    try:
        old=read(BANK)
        for n in GROUPS:
            h=prior(n,old)
            proposals={m:entry(n,m) for m in ("typefly","srdrone","flexed")}
            for bits,p in product(masks(n),PHASES):
                for arm in METHODS:
                    if arm in ("srdrone","typefly"):
                        result=paper(n,arm,bits,p,proposals[arm],engine,h,bank)
                    else:
                        result=candidate(n,arm,bits,p,proposals["flexed"],h,bank)
                    yield dict(group=n,task=NAMES[n],case="".join(str(int(b)) for b in bits),
                               profile=p,arm=arm,**result)
    finally:
        engine.close()


def additions(bank,arms=ORDER_ARMS):
    """Only run the new costs. Preserve every old control and failure."""
    old=read(BANK)
    for n in GROUPS:
        h=prior(n,old)
        proposed=entry(n,"flexed")
        has_order="after_survey" in proposed["work"]
        for bits,profile,arm in product(masks(n),PHASES,arms):
            variant="unchanged" if arm=="advisory-legacy" else "supported-pair"
            checks={}
            def observe(events,model):
                selected=[v for v in events if v["event"]=="pair-delegation"]
                if len(selected)!=1 or selected[0]["advisory"]!=has_order:
                    raise ValueError("Unexpected order authority")
                checks.update(advisory=has_order,issued=[k for k,_ in model.asked],
                              exchanges=sum(e["event"]=="return-sweep" for e in events))
            result=candidate(n,variant,bits,profile,proposed,h,bank,
                             options=dict(independent_follow=True),watch=observe)
            yield dict(group=n,task=NAMES[n],case="".join(str(int(b)) for b in bits),
                       profile=profile,arm=arm,**checks,**result)


def summarize(data,methods=METHODS,subject="supported-pair"):
    store={(r["group"],r["case"],r["profile"],r["arm"]):r for r in data}
    expected={(n,"".join(str(int(b)) for b in bits),p,a) for n in GROUPS
              for bits,p,a in product(masks(n),PHASES,methods)}
    if len(data)!=len(store) or set(store)!=expected:
        raise ValueError("Incomplete matrix")
    conditions=[("all","all")]+[("task",v) for v in NAMES.values()]+[("profile",p) for p in PHASES]
    for kind,value in conditions:
        for arm in methods:
            selected=[r for r in data if r["arm"]==arm and (kind=="all" or r[kind]==value)]
            def compare(r):
                return store[r["group"],r["case"],r["profile"],subject]
            use=[r for r in selected if r["complete"] and compare(r)["complete"]]
            def avg(values):
                return round(mean(values),6) if use else ""
            gain=[r["elapsed"]-compare(r)["elapsed"] for r in use]
            yield dict(scope=kind,group=value,arm=arm,n=len(selected),supported=len(use),
                      faster=sum(d>1.e-5 for d in gain),slower=sum(d< -1.e-5 for d in gain),
                      gain_s=avg(gain),max_stream_gain_s=avg(r["best_first_s"]-compare(r)["elapsed"] for r in use),
                      **{k:avg(r[k] for r in use) for k in ("calls","wait","overlap","travel","elapsed")},
                      expired=sum(r.get("expired",0) for r in use))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("bank",type=Path)
    p.add_argument("ledger",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--table",type=Path)
    p.add_argument("--add-order-to",type=Path,help="Frozen program control log, no rerun of existing controls")
    opt=p.parse_args()
    if not opt.read:
        from scripts.flexed_v8_scalar_bank import checked
        b=checked(opt.bank)
        with opt.ledger.open("x") as out:
            for r in (additions(b) if opt.add_order_to else blocks(b)):
                print(json.dumps(r,allow_nan=False),file=out,flush=True)
    def load(path):
        return [json.loads(line) for line in path.read_text().splitlines()]
    rows=load(opt.ledger)
    if opt.add_order_to:
        base=load(opt.add_order_to)
        list(summarize(base))
        table=list(summarize(base+rows,METHODS+ORDER_ARMS,"advisory-matched"))
    else:
        table=list(summarize(rows))
    if opt.table:
        save_table(opt.table,table)
    for r in table[:len(METHODS)+(len(ORDER_ARMS) if opt.add_order_to else 0)]:
        print(*(r[k] for k in ("arm","n","supported","faster","slower","gain_s","max_stream_gain_s","elapsed")))
