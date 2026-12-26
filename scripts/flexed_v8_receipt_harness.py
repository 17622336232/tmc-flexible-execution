"""Replay an ordinary task loop with observable responses and CPU on the clock.

The test double alone sees synthetic values and response durations. All
model calls, evidence acceptance, physical actions, live pending checks
and final delivery use the standard actuator and public task specification.
"""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time,perf_counter,process_time
from types import SimpleNamespace
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from experiments.task_attack import agent
from research.flexed_v8 import (departure,material_execution,mobile_execution as control,native,
                                 paired_execution,sweep_runtime,task_constraints)
from research.flexed_v8.schedule import metrics
from research.flexed_v8.referee import lines
from scripts.flexed_v8_material_ablation import BodyClock,SingleServer


def costs(env):
    physical=metrics(env.spans)
    with_cpu=metrics([(a,b,"photo" if k=="cpu" else k,name) for a,b,k,name in env.spans])
    spent=sum(b-a for a,b,k,_ in env.spans if k=="cpu")
    elapsed=env.now-env.start
    if (abs(elapsed-with_cpu["physical_s"]-with_cpu["wait_s"])>.0001 or
            abs(with_cpu["physical_s"]-spent-physical["physical_s"])>.0001):
        raise ValueError("Missing or overlapping control time")
    return dict(elapsed=elapsed,wait=with_cpu["wait_s"],model_only=physical["wait_s"],
                overlap=physical["overlap_s"],cpu_ms=1000*spent,
                cpu_hidden_ms=1000*(physical["wait_s"]-with_cpu["wait_s"]),
                travel=env.motion,shots=len(env.frames),calls=physical["calls"])


class Charge:
    """Charge before the live prelaunch check. The cost of a quote cannot be free."""
    def __init__(self,body,*,fixed_ms=None):
        self.body=body
        self.fixed_ms=fixed_ms
        self.counters=[]

    def post(self,name,measured):
        value=measured if self.fixed_ms is None else self.fixed_ms*.001
        if not 0<=value<10.:
            raise ValueError("Invalid computation interval")
        t=self.body.now
        self.body.now+=value
        self.counters.append((name,measured))
        self.body.spans.append((t,self.body.now,"cpu",name))

    def bind(self,stack):
        base=material_execution.MaterialWork.quote
        logger=control.RowRobot.log
        def quote(work,*args,**kwargs):
            t=perf_counter()
            result=base(work,*args,**kwargs)
            self.post("pending",perf_counter()-t)
            return result
        def log(r,kind,**kwargs):
            stage=kwargs.get("stage")
            if "compute_s" in kwargs and stage not in ("pending","after-shutter"):
                self.post(stage or kind,kwargs["compute_s"])
            logger(r,kind,**kwargs)
        stack.enter_context(patch.object(material_execution.MaterialWork,"quote",quote))
        stack.enter_context(patch.object(control.RowRobot,"log",log))


def execute(cfg,settings,history,start,assess,*,fixed_ms=None,configure=None):
    with TemporaryDirectory() as tmp,ExitStack() as stack:
        root=Path(tmp)
        body=BodyClock(root,cfg["transfer"]["scene"])
        body.upload=1.2
        body.structured=True
        body.omit_order=body.forward_follow=False
        clock=lambda:body.now
        for module in (control,native,departure,paired_execution,material_execution,sweep_runtime,task_constraints):
            stack.enter_context(patch.object(module,"monotonic",clock))
        stack.enter_context(patch.object(agent,"time",SimpleNamespace(monotonic=clock,time=time)))
        stack.enter_context(patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM=agent.SYSTEM)))
        model=start(body)
        def server(max_workers):
            return SingleServer(model,max_workers)
        stack.enter_context(patch.object(material_execution,"ThreadPoolExecutor",server))
        stack.enter_context(patch.object(material_execution,"wait",SingleServer.wait))
        cpu=Charge(body,fixed_ms=fixed_ms)
        cpu.bind(stack)
        robot=control.RowRobot(body,history,settings,root)
        if configure:
            configure(stack,robot)
        entered=process_time()
        report,_=control.run(robot,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],model=model,
                             trace=Timeline(root/"timeline.jsonl"),method="flexed",settings=settings,started=body.start)
        # Include uninstrumented validation, interpreter, local camera and
        # record handling for the paired CPU diagnostic. Never bill it twice.
        process_ms=1000*(process_time()-entered)
        data=lines(root/"scheduler.jsonl")
        detail=assess(body,model,report,data)
        if (report.get("outcome")!="accepted" or robot.ledger.violations or robot.ledger.conflict
                or robot.ledger.outstanding or body.active!="H" or body.motion>settings["motion_budget"]
                or body.now>body.until or model.calls>model.request_budget.limit):
            raise ValueError("Incomplete or unsupported task")
        usage=costs(body)
        if usage["calls"]!=model.calls:
            raise ValueError("Unaccounted service")
        events=[v for v in data if v["event"]=="advance"]
        for e in events:
            if (not e["sent"]<=e["local_write"]<=e["t"]<model.ends[e["step"]]
                    or abs(e["local_write"]-e["sent"]-model.submissions[e["step"]])>.000001):
                raise ValueError("No remaining work window on actual departure")
        return dict(complete=True,**usage,**detail,checks=len(cpu.counters),process_ms=process_ms,
                    peak_ms=1000*max((s for n,s in cpu.counters),default=0.),
                    clipped=sum(v.get("why")=="calculation-limit" for v in data),
                    cancelled=sum(v.get("why")=="changed-or-unavailable" for v in data),
                    P=sum(v["selected"].startswith("P") for v in events),
                    G=sum(v["selected"].startswith("G") for v in events),
                    legs=[v[-1] for v in body.spans if v[2]=="move"])
