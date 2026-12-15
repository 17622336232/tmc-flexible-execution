"""Controlled event clocks on the *same* GPT action loop, with scripted observations.

No external service, no camera pixels, no live robot. The service emulator
alone has the return tape. Its answer is applied only at an observable
receipt. Policy input contains neither a future time nor a condition mask.
"""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import time
from types import SimpleNamespace
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from experiments.task_attack import agent
from research.flexed_v8 import (departure,material_execution,mobile_execution as control,native,
                                 paired_execution,sweep_runtime)
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile import distance
from research.flexed_v8.referee import read,lines
from research.flexed_v8.schedule import metrics
from scripts.flexed_v8_material_control import MODES
from scripts.flexed_v8_material_protocol import CLOCK,PAIRS,GROUPS,trial,files,controls
from scripts.flexed_v8_diagnostics import write


class BodyClock:
    def __init__(self,root,scene):
        self.root=root
        self.epoch="controlled"
        self.active="H"
        self.goals=dict(stations(scene,4),H=dict(x=-6.,y=-3.,z=1.2,yaw=.74))
        self.motion=0.
        self.spans=[]
        self.start=self.now=1000.
        self.until=self.start+720
        self.frames={}
        self.geometry={}
        self.platform=SimpleNamespace(adapter=self,evidence_scene_epoch=lambda:self.epoch,check_goal=lambda p:True)

    def snapshot(self):
        p=self.goals[self.active]
        return dict(position={k:p[k] for k in "xyz"},yaw=p["yaw"])

    def move(self,k,*,single=False):
        t=self.now
        duration=distance(self.goals[self.active],self.goals[k])+(2. if k=="H" else 1.2)
        self.active=k
        self.motion+=duration
        self.now+=duration
        self.spans.append((t,self.now,"move",k))

    def photograph(self):
        t=self.now
        self.now+=.27
        key="frame"+str(len(self.frames))
        self.spans.append((t,self.now,"photo",self.active))
        data=key.encode("ascii")
        (self.root/(key+".jpg")).write_bytes(data)
        meta=dict(epoch=self.epoch,key=self.active,after=t,ros_stamp=t+.1,camera_begin=t,received=self.now,
                  sha256=sha256(data).hexdigest(),**self.snapshot())
        self.frames[key]=meta
        self.geometry[key]=self.snapshot()
        return key


class Delivery:
    """Only an arrival signal can end this slot. Answers are not presampled."""
    def __init__(self,model,ask):
        self.model,self.ask=model,ask
        model.calls+=1
        model.dispatch_signal.set()
        self.end=model.slot()

    def done(self):
        return self.model.env.now>=self.end

    def result(self):
        self.model.env.now=max(self.model.env.now,self.end)
        return self.ask()


class SingleServer:
    def __init__(self,model,max_workers):
        assert max_workers==1
        self.model=model

    def __enter__(self):
        return self

    def __exit__(self,*args):
        return False

    def submit(self,ask):
        return Delivery(self.model,ask)

    @staticmethod
    def wait(futures,timeout):
        task,=futures
        env=task.model.env
        env.now=min(task.end,env.now+max(0.,timeout))


class Answers:
    """A synthetic camera. Actual times and signs are private to this test double."""
    def __init__(self,env,schema,bits,seconds):
        self.env,self.schema,self._answers,self._seconds=env,schema,bits,seconds
        self.calls=0
        self.wall_seconds=0.
        self.request_budget=SimpleNamespace(limit=14)
        self.dispatch_signal=None
        self.asked=[]

    def slot(self):
        start=self.env.now
        end=start+(6. if self.calls==1 else self._seconds)
        self.env.spans.append((start,end,"model",self.calls))
        self.wall_seconds+=end-start
        return end

    def observation(self,k):
        i=int(k[1:])-1
        spec=self.schema
        if k.startswith("S"):
            if getattr(spec,"pair_sources",False):
                ids=list(spec.registry)
                if spec.single_target:
                    at=ids.index(spec.target)
                    to=self._answers.index(True)
                    ids[to],ids[at]=ids[at],ids[to]
                return dict(reading=dict(asset_id=ids[i],possible=self._answers[i],
                            **({} if spec.single_target else dict(blocked=not self._answers[i]))))
            if spec.collective:
                return {spec.first:4 if self._answers[i] else 1}
            return {spec.first:1 if self._answers[i] else 4}
        if getattr(spec,"pair_sources",False):
            return dict(fixture=dict(extinguisher_present=i%2==0,possible=spec.single_target or i%2==0))
        return {spec.second:"BAY-%02d"%(i+1)}

    def request(self,prompt,data,images):
        if self.dispatch_signal is None:
            self.calls+=1
            self.env.now=self.slot()
        if self.calls>self.request_budget.limit:
            raise AssertionError("Extra request")
        if self.calls==1:
            # The same ordinary GPT proposal in every ablation. This is a
            # controlled conditional offer, not spontaneous detection.
            job=dict(sweep=["S1","S2","S3","S4"],after_survey=["D4","D3","D2","D1"],
                     on_read="each",on_follow="each",finish="H")
            if not getattr(self.schema,"pair_sources",False):
                job.update(detail_if=self.schema.rule)
            elif not self.schema.single_target:
                job.update(keep_if=dict(blocked=False,extinguisher_present=True))
            return dict(work=job,action=dict(type="move",goal="S1"))
        probes=data.get("question_photos") or []
        if len(probes)!=1 or len(images)!=1:
            raise ValueError("Control requires a supported singleton task")
        q=probes[0]
        k=q["view"]
        meta=read(self.env.root/(q["image_id"]+".json"))
        start=next(s for s,_,kind,num in self.env.spans if kind=="model" and num==self.calls)
        if (meta["key"]!=k or meta["received"]>start or meta["sha256"]!=sha256(images[0]["data"]).hexdigest()):
            raise ValueError("Question preceded its source")
        self.asked.append((k,q["image_id"]))
        return dict(records=[dict(object_id=k,facts=self.observation(k),evidence_image_id=q["image_id"])])


def masks(n):
    for bits in product((False,True),repeat=4):
        if n==40 and sum(bits)!=1 or n==41 and not any(bits):
            continue
        yield bits

def run(n,bits,seconds,mode,history):
    cfg=trial(n)
    setup=controls(cfg)
    # Hold the submitted question widths fixed in *every* control to
    # isolate physical scheduling. The online comparisons allow grouping.
    setup["policy"].update(disable_grouping=True,**MODES[mode])
    with TemporaryDirectory() as tmp,ExitStack() as stack:
        root=Path(tmp)
        body=BodyClock(root,cfg["transfer"]["scene"])
        clock=lambda:body.now
        for module in (control,native,departure,paired_execution,material_execution,sweep_runtime):
            stack.enter_context(patch.object(module,"monotonic",clock))
        stack.enter_context(patch.object(agent,"time",SimpleNamespace(monotonic=clock,time=time)))
        stack.enter_context(patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM=agent.SYSTEM)))
        model=Answers(body,setup["inspection"],bits,seconds)
        def server(max_workers):
            return SingleServer(model,max_workers)
        stack.enter_context(patch.object(material_execution,"ThreadPoolExecutor",server))
        stack.enter_context(patch.object(material_execution,"wait",SingleServer.wait))
        robot=control.RowRobot(body,history,setup,root)
        result,_=control.run(robot,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],model=model,
                             trace=Timeline(root/"timeline.jsonl"),method="flexed",settings=setup,started=body.start)
        delivered={r["object_id"]:r["evidence_image_id"] for r in result["records"]}
        # External check only after completion. No answer enters scheduling
        # until its own request returns.
        needed={"D"+str(i+1) for i,v in enumerate(bits) if v}
        if n==40:
            needed.add("S"+str(bits.index(True)+1))
        else:
            needed.update("S%d"%i for i in range(1,5))
        if (result["outcome"]!="accepted" or not needed<=set(delivered) or
                not all((k,v) in model.asked for k,v in delivered.items()) or len(set(model.asked))!=len(model.asked)
                or robot.ledger.violations or robot.ledger.conflict or body.active!="H"):
            raise ValueError("Incomplete or unsourced control")
        log=lines(root/"scheduler.jsonl")
        actions=[v for v in log if v["event"]=="advance"]
        quotes=[v for v in log if v.get("stage") in ("pending","after-shutter")]
        times=[v["compute_s"] for v in log if "compute_s" in v]
        clockdata=metrics(body.spans)
        elapsed=body.now-body.start
        if abs(clockdata["physical_s"]+clockdata["wait_s"]-elapsed)>.0001:
            raise ValueError("Unexplained virtual interval")
        return dict(scope=n,case="".join(str(int(v)) for v in bits),seconds=seconds,mode=mode,
                    elapsed=round(elapsed,6),calls=model.calls,wait=round(clockdata["wait_s"],6),
                    overlap=round(clockdata["overlap_s"],6),travel=round(body.motion,6),
                    shots=len(body.frames),W=sum(q["selected"]=="W" for q in quotes),
                    P=sum(v["selected"].startswith("P") for v in actions),
                    G=sum(v["selected"].startswith("G") for v in actions),
                    delayed=sum(r["event"]=="postponed" for r in log),
                    held=sum(r["event"]=="consumed-material" for r in log),
                    unused=sum(r["event"]=="unused-material" for r in log),
                    checks=len(times),cpu_ms=round(sum(times)*1000,4),
                    bound=round(elapsed+.04*len(times),6),
                    expired=sum(t>.04 for t in times))


def evaluate(seconds=(2.,5.,10.)):
    for n in GROUPS:
        cfg=trial(n)
        files(cfg)
        prior=dict(read(cfg["history"]),two_views=read(CLOCK))
        for duration in seconds:
            for bits in masks(n):
                for mode in MODES:
                    yield run(n,bits,duration,mode,prior)


def aggregates(rows):
    """Publish all cells at cohort resolution, including negative effects."""
    data=defaultdict(list)
    for r in rows:
        data[r["scope"],r["seconds"],r["mode"]].append(r)
    if len(data)!=len(GROUPS)*len(MODES)*3:
        raise ValueError("Incomplete clock grid")
    for (scope,seconds,name),traces in sorted(data.items()):
        keys={"".join(str(int(v)) for v in b) for b in masks(scope)}
        if keys!={r["case"] for r in traces} or len(keys)!=len(traces):
            raise ValueError("Missing conditional path")
        yield dict(scope=scope,seconds=seconds,mode=name,branches=len(keys),
            **{k:round(mean(v[k] for v in traces),6) for k in ("elapsed","wait","travel","shots","bound","cpu_ms")},
            **{k:sum(v[k] for v in traces) for k in ("W","P","G","delayed","held","unused","expired")})


def summary(rows):
    by=defaultdict(dict)
    for row in rows:
        cell=by[row["scope"],row["seconds"],row["case"]]
        if row["mode"] in cell:
            raise ValueError("Repeated cell")
        cell[row["mode"]]=row
    if any(set(r)!=set(MODES) for r in by.values()):
        raise ValueError("Partial ablation")
    for n,s in sorted({(key[0],key[1]) for key in by}):
        pairs=[values for key,values in by.items() if key[:2]==(n,s)]
        print(n,s,len(pairs),{mode:round(mean(r[mode]["elapsed"] for r in pairs),3) for mode in MODES},
              "counts",{k:sum(r["full"][k] for r in pairs) for k in ("P","G","delayed","held","unused")})
    print("Rows",len(rows),"expired",sum(r["expired"] for r in rows))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--build",type=Path)
    parser.add_argument("--read",type=Path)
    parser.add_argument("--publish",type=Path,help="Exclusive aggregate table output")
    args=parser.parse_args()
    if bool(args.read)==bool(args.build):
        parser.error("Select --build or --read")
    if args.build:
        rows=list(evaluate())
        write(args.build,rows)
    else:
        rows=read(args.read)
    if args.publish:
        from scripts.flexed_v8_cohort_report import save_table
        save_table(args.publish,list(aggregates(rows)))
    summary(rows)
