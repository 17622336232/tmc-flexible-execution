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
from scripts.flexed_v8_material_protocol import CLOCK,PAIRS,GROUPS,trial,files,controls,STRUCTURED_GROUPS,history_path,SHARED_GROUPS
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
        duration=(self.action_clock("move",self.active,k) if hasattr(self,"action_clock")
                  else distance(self.goals[self.active],self.goals[k])+(2. if k=="H" else 1.2))
        self.active=k
        self.motion+=duration
        self.now+=duration
        self.spans.append((t,self.now,"move",k))

    def photograph(self):
        t=self.now
        self.now+=self.action_clock("photo",self.active,self.active) if hasattr(self,"action_clock") else .27
        key="frame"+str(len(self.frames))
        self.spans.append((t,self.now,"photo",self.active))
        data=self.pixels(self.active) if hasattr(self,"pixels") else key.encode("ascii")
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
        self.started=model.env.now
        model.calls+=1
        signal=model.dispatch_signal
        if not hasattr(signal,"on_reservation"):
            signal.set()
            self.end=model.slot()
            return
        env=model.env
        marks={}
        start=env.now
        signal.on_reservation(start,lambda:marks.get("written"))
        self.end=model.slot()
        delay=model.write_elapsed() if hasattr(model,"write_elapsed") else env.upload
        if signal.is_set():
            raise ValueError("Service opened motion while still connecting")
        if delay is None:
            env.now=self.end
            self.failed=True
            return
        # Compare absolute virtual timestamps. Subtraction across a
        # floating point exponent boundary can turn 6.5 into 6.49999...
        # and reject the exact no-window case.
        if not (delay>=0 and start+delay<=self.end):
            raise ValueError("Impossible submission time")
        env.now=start+delay
        marks["written"]=env.now
        if not signal.is_set():
            raise ValueError("Missing service gate")

    def done(self):
        return self.model.env.now>=self.end

    def result(self):
        self.model.env.now=max(self.model.env.now,self.end)
        if getattr(self,"failed",False):
            raise TimeoutError("No local image write")
        if getattr(self.model.dispatch_signal,"collect_time",False):
            # Publish an observed timestamp only after this request ends.
            self.model.last_experiment_clock=(self.model.calls,self.started,self.end)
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
            if spec.first=="cracked":
                return {spec.first:self._answers[i]}
            if spec.first=="blocked":
                return {spec.first:not self._answers[i]}
            if spec.collective:
                high=(spec.op=="all_max")==self._answers[i]
                return {spec.first:4 if high else 1}
            return {spec.first:1 if self._answers[i] else 4}
        if getattr(spec,"pair_sources",False):
            return dict(fixture=dict(extinguisher_present=i%2==0,possible=spec.single_target or i%2==0))
        if spec.second=="extinguisher_present":
            return {spec.second:i%2==0}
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
            if getattr(self.env,"forward_follow",False):
                job["after_survey"].reverse()
            if getattr(self.env,"omit_order",False):
                for name in ("after_survey","sweep","on_read","on_follow"):
                    job.pop(name)
            if not getattr(self.schema,"pair_sources",False):
                job.update(detail_if=self.schema.rule)
            elif not self.schema.single_target:
                job.update(keep_if=dict(blocked=False,extinguisher_present=True))
            if self.env.structured:
                job["coverage"]="one" if getattr(self.schema,"single_target",False) else "all"
                if "detail_if" in job:
                    job["detail_if"]=dict(field=self.schema.first,op=self.schema.op,value=self.schema.limit)
                elif self.schema.single_target:
                    job["keep_if"]=dict(asset_id=self.schema.target)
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
    schema=controls(trial(n))["inspection"]
    for bits in product((False,True),repeat=4):
        if getattr(schema,"single_target",False) and sum(bits)!=1 or schema.collective and not any(bits):
            continue
        yield bits

def run(n,bits,seconds,mode,history,*,recording=None,extras=None,upload=1.2,
        forward_follow=False,examine=None,omit_order=False):
    from scripts.flexed_v8_material_protocol import mission_costs
    from research.flexed_v8 import task_constraints
    from scripts.flexed_v8_generalization import config
    from scripts.flexed_v8_row import public_controls
    cfg=config(n) if 81<=n<=87 else trial(n)
    history=mission_costs(cfg,history)
    setup=public_controls(cfg) if "field_clock_sha256" in cfg else controls(cfg)
    if "field_clock_sha256" in cfg:
        from scripts.flexed_v8_field_protocol import calibrate
        history=calibrate(cfg,history,None)
    if extras and extras.get("phase_history"):
        from research.flexed_v8.phase_history import calibrated
        history=calibrated(history,history["stage_bank"],setup["inspection"],setup["policy"]["min_rows"],
                           panel_only=extras.get("panel_only",False))
    if recording is not None:
        setup["policy"].update(typed_guards=True)
        if getattr(recording,"measured",False):
            setup["policy"].update(require_write=True)
    # Hold the submitted question widths fixed in *every* control to
    # isolate physical scheduling. The online comparisons allow grouping.
    setup["policy"].update(disable_grouping=True,**MODES[mode])
    if extras:
        if set(extras)-{"protect_next_wait","observed_rate","separate_outstanding",
                        "exchange_at_receipt","transfer_setup","schedule_historical","return_sweep","reopen_local","serve_known",
                        "balance_layouts","schedule_released","certify_implicit","forecast_released",
                        "disable_grouping","typed_camera","phase_pricing","stage_cost","frame_rejoin","phase_history",
                        "program_calendar","arrival_exchange","panel_outcomes","panel_only",
                        "scalar_camera","scalar_shapes","measured_details","independent_follow","finite_search",
                        "strict_search_history","confirm_status","staged_quotes","ready_pair","width_preference",
                        "release_geometry","movement_only","disable_material","disable_forward","two_way_width",
                        "retained_group","price_collection","retain_explicit","uniform_group_views",
                        "support_groups","prefix_history","always_required",
                        "local_series","recent_pace","local_deadline_s","local_reduction",
                        "required_transit","stall_reserve_s","split_survey"}:
            raise ValueError("Unknown cost control")
        if extras.get("local_series") and extras.get("local_deadline_s")!=cfg["per_request"]:
            raise ValueError("Unbound local service deadline")
        setup["policy"].update(extras)
        if extras.get("independent_follow"):
            from dataclasses import replace
            # Only the already inspected set of task instructions has a
            # known absence of a user-specified secondary order.
            from scripts.flexed_v8_joint_protocol import study,GROUPS as checked
            if n not in checked or cfg!=study(n):
                raise ValueError("No certified secondary-order scope")
            setup["timing_scope"]=replace(setup["timing_scope"],independent_follow=True)
    with TemporaryDirectory() as tmp,ExitStack() as stack:
        root=Path(tmp)
        body=BodyClock(root,cfg["transfer"]["scene"])
        body.structured=setup["policy"].get("typed_guards",False)
        body.upload=upload
        body.forward_follow=forward_follow
        body.omit_order=omit_order
        clock=lambda:body.now
        for module in (control,native,departure,paired_execution,material_execution,sweep_runtime,task_constraints):
            stack.enter_context(patch.object(module,"monotonic",clock))
        stack.enter_context(patch.object(agent,"time",SimpleNamespace(monotonic=clock,time=time)))
        stack.enter_context(patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM=agent.SYSTEM)))
        model=(Answers(body,setup["inspection"],bits,seconds) if recording is None else recording(body))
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
        if recording is not None:
            needed=model.required(delivered,result["records"])
        elif getattr(setup["inspection"],"single_target",False):
            needed.add("S"+str(bits.index(True)+1))
        else:
            needed.update("S%d"%i for i in range(1,5))
        if (result["outcome"]!="accepted" or not needed<=set(delivered) or
                not all((k,v) in model.asked for k,v in delivered.items()) or len(set(model.asked))!=len(model.asked)
                or robot.ledger.violations or robot.ledger.conflict or body.active!="H"):
            raise ValueError("Incomplete or unsourced control")
        log=lines(root/"scheduler.jsonl")
        if examine is not None:
            examine(log)
        actions=[v for v in log if v["event"]=="advance"]
        if setup["policy"].get("require_write"):
            def write_clock(a):
                return (model.submissions[a["step"]] if hasattr(model,"submissions") else upload)
            if any(not a["sent"]<=a["local_write"]<=a["t"] or
                   abs(a["local_write"]-a["sent"]-write_clock(a))>1e-6 for a in actions):
                raise ValueError("Advance lacked a written job")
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


def evaluate(seconds=(2.,5.,10.),groups=GROUPS,upload=1.2):
    for n in groups:
        cfg=trial(n)
        files(cfg)
        prior=dict(read(cfg["history"]),two_views=read(history_path(cfg)))
        for duration in seconds:
            for bits in masks(n):
                for mode in MODES:
                    yield run(n,bits,duration,mode,prior,upload=upload)


def aggregates(rows,groups=GROUPS):
    """Publish all cells at cohort resolution, including negative effects."""
    data=defaultdict(list)
    for r in rows:
        data[r["scope"],r["seconds"],r["mode"]].append(r)
    if len(data)!=len(groups)*len(MODES)*3 or set(v[0] for v in data)!=set(groups):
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


def compare_pricing(*,target=None):
    """Repeat the same decision grids with and without an opportunity debit.

    This test never changes any unseen online trial. The extra prefix-rate
    hypothesis is tested here, not enabled by the registered online model.
    """
    from research.flexed_v8.conditional_choice import cross_validate_counts
    from collections import defaultdict
    series=read(CLOCK)
    for field,condition in (("box_count",lambda v:v<3),("blocked",lambda v:v is False)):
        panels=defaultdict(set)
        for row in series:
            if row["field"]==field and row["n"]==4 and row["status"]=="complete":
                panels[row["block"]].add(sum(condition(v) for v in row["outcome"]))
        counts=sorted(next(iter(v)) for v in panels.values() if len(v)==1)
        print(field,"complete unique panels",len(counts),"Brier",cross_validate_counts(counts,4))
    if target:
        variants={"incumbent":{},"protected":{"protect_next_wait":True},
                  "local-rate":{"protect_next_wait":True,"observed_rate":True}}
        trials={key:[] for key in variants}
        for n in GROUPS:
            cfg=trial(n)
            files(cfg)
            prior=dict(read(cfg["history"]),two_views=series)
            for s in (2.,5.,10.):
                for bits in masks(n):
                    for key,flags in variants.items():
                        trials[key].append(run(n,bits,s,"full",prior,extras=flags))
        write(target,trials)
    else:
        trials={"incumbent":[v for v in read(CLOCK.parent/"closed-loop-v1.json") if v["mode"]=="full"],
                "protected":read(CLOCK.parent/"future-opportunity-01.json"),
                "local-rate":read(CLOCK.parent/"future-and-conditional-01.json")}
    expected={(n,s,"".join(str(int(v)) for v in b)) for n in GROUPS for s in (2.,5.,10.) for b in masks(n)}
    for key,data in trials.items():
        if {(r["scope"],r["seconds"],r["case"]) for r in data}!=expected or len(data)!=len(expected):
            raise ValueError("Unmatched event grids")
        print(key,"expiries",sum(r["expired"] for r in data))
        for n in (None,*GROUPS):
            batches=([j for j in range(5)] if n==39 else [])+[None]
            for j in batches:
                cell=[r for r in data if (n is None or r["scope"]==n)
                      and (j is None or r["case"].count("1")==j)]
                print(key,n,j,len(cell),*(round(mean(r[k] for r in cell),5)
                      for k in ("elapsed","bound","P","G","calls")))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--build",type=Path)
    parser.add_argument("--read",type=Path)
    parser.add_argument("--publish",type=Path,help="Exclusive aggregate table output")
    parser.add_argument("--pricing",action="store_true",help="Review pricing grids, --build for a fresh copy")
    family=parser.add_mutually_exclusive_group()
    family.add_argument("--typed",action="store_true",help="Four typed tasks with a separate local submission clock")
    family.add_argument("--shared",action="store_true",help="Shared read coverage and third physical scene")
    args=parser.parse_args()
    selected=SHARED_GROUPS if args.shared else STRUCTURED_GROUPS if args.typed else GROUPS
    if args.pricing:
        if args.read or args.publish:
            parser.error("Only --build applies to --pricing")
        compare_pricing(target=args.build)
        raise SystemExit
    if bool(args.read)==bool(args.build):
        parser.error("Select --build or --read")
    if args.build:
        rows=list(evaluate(groups=selected))
        write(args.build,rows)
    else:
        rows=read(args.read)
    if args.publish:
        from scripts.flexed_v8_cohort_report import save_table
        save_table(args.publish,list(aggregates(rows,selected)))
    summary(rows)
