"""Execute token-limited camera scripts on the original task and official interpreters.

A deterministic test double emits observations ONLY for freshly submitted
attachments. The model never sees an evaluator mask. The simulated sensor's
values are historical GPT judgements, including its mistakes.
"""
from contextlib import ExitStack
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from math import pi
from pathlib import Path
from statistics import median
from time import monotonic as wall,time
from types import SimpleNamespace
from unittest.mock import patch
import re

from experiments.task_attack import agent
from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import native,baselines,material_execution
from research.flexed_v8.referee import read,lines,where
from research.flexed_v8.evidence import inspect_contract,HEADINGS
from research.flexed_v8.history import digest
from research.flexed_v8.reference import statements,bt_modules
from scripts.flexed_v8_material_ablation import SingleServer
from scripts.flexed_v8_refresh_receipts import BASE
from scripts.flexed_v8_revisit_render import NativeRoomBackend

TASKS=((1,"three-views"),(2,"reverse"),(5,"end-left"),(5,"end-right"))
ARMS=("response","common","srdrone","typefly","eager","experience")
CLOCKS=("steady","no-window")
EVENTS=("unchanged","side","terminal","reset")
HISTORY="3e1711b8f0ef3bd893f6fe6351b9d14da6ba51ef421cb5cb049d85f4478cf515"
LOCK="3301cbbd30729170a379630aefc73502f0638e46e8b2e1b1afcb87c24a5c1bc2"


@lru_cache(None)
def prior():
    p=BASE/"profile-11-typed.json"
    if digest(p)!=HISTORY or digest(Path("docs/FLEXED_V8_REVISIT_PROTOCOL.md"))!=LOCK:
        raise ValueError("Use the registered development history")
    return read(p)


@lru_cache(None)
def template(i,name):
    if (i,name) not in TASKS:
        raise ValueError("Not an archived three-orientation task")
    cfg=read("config/flexed_v8_matched_%02d.json"%i)
    case,=[v for v in cfg["cases"] if v["id"]==name]
    task=case["instruction"]
    folder=BASE/cfg["id"]/name
    compiled=inspect_contract(task)
    if not compiled or len(compiled.work)!=3 or any(x.gate for x in compiled.work):
        raise ValueError("Different scope")
    source={}
    plans={}
    for label in ("original","flexed","srdrone","typefly"):
        path=folder/label/"private/robot"
        calls=lines(path/"model_calls.jsonl")
        if any(q["input"]["authorized_task"]!=task or q["model"]!="gpt-6.1-terra"
               or q["reasoning_effort"]!="medium" for q in calls):
            raise ValueError("Different model or task")
        source[label]=calls
        plans[label]=calls[0]["output"]
    ordinary=source["original"]
    acts=[q["output"]["action"] for q in ordinary]
    if [q["type"] for q in acts]!=["move","move","submit"]:
        raise ValueError("Not a three exposure ordinary controller")
    anchor=read(folder/"original/result.json")["anchor"]
    planned=tuple(where(dict(position={k:a["goal"][k] for k in "xyz"},yaw=a["goal"]["yaw"]),anchor)
                  for a in acts[:2])
    if (set(planned)!={"左侧","右侧"} or planned[-1]!=compiled.finish or
            plans["flexed"]["action"]!=acts[0]):
        raise ValueError("An offered move is not equivalent to the first ordinary move")
    root=folder/"original/private/robot"
    names={q.view:q.name for q in compiled.work}
    raw={}
    for job in ordinary:
        key=job["input"]["current_image_id"]
        p=root/(key+".jpg")
        m=read(root/(key+".json"))
        if digest(p)!=m["sha256"] or m["sha256"]!=job["image_sha256"][-1]:
            raise ValueError("Damaged reference")
        raw[where(m,anchor)]=p
    table={}
    for r in ordinary[-1]["output"]["report"]["records"]:
        k=r["object_id"]
        view=compiled.fields[k].view
        if r["evidence_image_id"]!=raw[view].stem or type(r["facts"].get("visible")) is not bool:
            raise ValueError("No historical reading on this view")
        table[k]=r["facts"]["visible"]
    if set(table)!=set(names.values()):
        raise ValueError("Incomplete reference")
    first=source["typefly"][0]
    preview=[v for v in lines(folder/"typefly/private/robot/baseline.jsonl")
             if v["event"]=="stream-dispatch" and v["t"]<=first["return_monotonic_seconds"]]
    lead=0.
    if preview:
        if preview[0]["statement"]!=statements(plans["typefly"]["program"],True)[0]:
            raise ValueError("Streamed prefix mismatch")
        lead=first["return_monotonic_seconds"]-preview[0]["t"]
    return cfg,case,SimpleNamespace(task=task,origin=anchor,views=planned,names=names,raw=raw,
                  table=table,acts=acts,plans=plans,lead=lead)


class Body:
    """Physical clock with either measured directions or new local renderer events."""
    stationary_refresh=True
    renew_once=True

    def __init__(self,basis,kind,sim):
        self.scene={"catalog":{"scene_conditions":dict(dynamic=False,state_version="public-static-room")}}
        self.view_degrees=90
        self.start=self.now=1000.
        self.spans=[]
        self.views=[]
        self.frames={}
        self.epoch="public-static-room"
        self.live=NativeRoomBackend(sim) if sim else None
        self.origin=self.live.anchor if self.live else basis.origin
        if where(self.origin,basis.origin)!="正面":
            raise ValueError("Different starting pose")
        self.here="正面"
        self.raw=basis.raw
        self.sig=sha256(basis.task.encode()).hexdigest()
        self.notice=kind
        self.site=basis.views[0] if kind=="side" else basis.views[1]
        self.topic=basis.names[self.site]
        self.cut=None
        self.valid_from={}
        self.revision_observed=None
        self.moves=prior()["motions"]
        self.repeats=prior()["repeat_samples"]
        self.photos=prior()["captures"]
        self.original_times={}
        self.elapsed_checks=[]

    def pulse(self):
        if self.cut is not None and self.now>=self.cut and self.revision_observed is None:
            self.revision_observed=self.now
            if self.notice=="reset":
                self.epoch="after-reset"
            elif self.notice!="unchanged":
                self.valid_from[self.topic]=self.cut

    def evidence_scene_epoch(self):
        self.pulse()
        return self.epoch

    def evidence_updates(self):
        self.pulse()
        return dict(task=self.sig,epoch=self.epoch,after=dict(self.valid_from))

    def snapshot(self):
        if self.live:
            return self.live.snapshot()
        return dict(position=self.origin["position"],yaw=self.origin["yaw"]+pi/2*HEADINGS[self.here])

    def move(self,goal):
        k=where({"position":{d:goal[d] for d in "xyz"},"yaw":goal["yaw"]},self.origin)
        if k is None:
            raise ValueError("Movement outside public poses")
        if k==self.here:
            return self.snapshot()
        began=self.now
        if self.live:
            t=wall()
            state=self.live.move(goal)
            self.now+=wall()-t
            if where(state,self.origin)!=k:
                raise ValueError("Physical turn not confirmed")
        else:
            edge=self.here+k
            self.now+=median((self.repeats if k in self.views else self.moves)[edge])
        self.spans.append((began,self.now,"move",k))
        self.here=k
        return self.snapshot()

    def observe(self):
        began=self.now
        if self.live:
            t=wall()
            rec,meta=self.live.observe()
            self.now+=wall()-t
            # Keep the original Unity exposure mapping separate. Virtual
            # transport time never replaces the captured Unity event.
            stamp=rec["ros_stamp"]
            rec["ros_stamp"]=began+(stamp-t)
            self.original_times[rec["ros_stamp"]]=stamp
        else:
            self.now+=median(self.photos)
            meta=self.snapshot()
            rec=dict(meta,ros_stamp=self.now,data=self.raw[self.here].read_bytes())
        self.spans.append((began,self.now,"photo",self.here))
        self.frames[rec["ros_stamp"]]=(self.here,sha256(rec["data"]).hexdigest(),began,self.now)
        self.views.append(self.here)
        return rec,meta


class Sensor:
    """A controlled observable service with real attachment IDs; no score input."""
    effort="medium"
    dispatch_signal=None
    stream=None

    def __init__(self,basis,r,env,arm,phase):
        self.env=env
        self.root=r
        self.actions=basis.acts
        self.results=basis.table
        self.schema=basis.names
        self.ordinary_path=basis.views
        self.last=basis.views[-1]
        self.initial=deepcopy(basis.plans.get(arm,basis.plans["flexed"]))
        self.arm=arm
        self.phase=phase
        self.calls=0
        self.checked=[]
        self.wall_seconds=0.
        self.request_budget=SimpleNamespace(limit=6)
        self.sets={}
        self.writes=[]
        self.fault=None
        self.removed=[]

    def slot(self):
        if self.calls>self.request_budget.limit:
            raise ValueError("Controlled service bound")
        env=self.env
        t=env.now
        end=t+6.
        if env.cut is None and self.last in env.views and env.notice!="unchanged":
            env.cut=t+2.
        self.sets[self.calls]=(t,end)
        self.writes.append(t+self.write_elapsed())
        self.wall_seconds+=end-t
        env.spans.append((t,end,"model",self.calls))
        return end

    def write_elapsed(self):
        return 6. if self.phase=="no-window" else 1.2

    def request(self,prompt,data,images):
        b=self.env
        if self.dispatch_signal is None:
            self.calls+=1
            end=self.slot()
            if self.calls==1 and self.stream:
                self.stream(end)
            b.now=max(b.now,end)
        start,end=self.sets[self.calls]
        sample=list(data.get("recent_images",[]))
        ids=[v["image_id"] for v in sample]+[data["current_image_id"]]
        if len(ids)!=len(images) or len(ids)!=len(set(ids)) or not prompt or b.now<end:
            raise ValueError("Unbound camera request")
        shown={}
        for token,image in zip(ids,images):
            meta=read(self.root/(token+".json"))
            frame=b.frames[meta["ros_stamp"]]
            if (frame[1]!=sha256(image["data"]).hexdigest() or frame[1]!=meta["sha256"] or frame[3]>start
                    or where(meta,b.origin)!=frame[0]):
                raise ValueError("Exposure not available at issue")
            shown[token]=frame[0]
        def one(token):
            key=self.schema[shown[token]]
            return dict(object_id=key,evidence_image_id=token,facts=dict(visible=self.results[key]))
        queries=data.get("question_photos")
        if not queries:
            fresh=[one(ids[-1])]
        else:
            if any(q["name"]!=self.schema[shown[q["image_id"]]] for q in queries):
                raise ValueError("Question and source disagree")
            fresh=[one(q["image_id"]) for q in queries]
        if getattr(self,"omit_once",None) and not self.removed:
            key=self.omit_once
            if any(q["object_id"]==key for q in fresh):
                fresh=[q for q in fresh if q["object_id"]!=key]
                self.removed.append(key)
        if self.fault and b.cut is not None:
            if (start<b.cut and self.fault in ("incoming","twice") or
                    start>b.cut and self.fault in ("renewal","twice")):
                bad=self.schema[self.last] if start<b.cut else b.topic
                if any(x["object_id"]==bad for x in fresh) and bad not in self.removed:
                    fresh=[x for x in fresh if x["object_id"]!=bad]
                    self.removed.append(bad)
        self.checked.append(dict(start=start,end=end,shown=ids,read=deepcopy(fresh)))
        if self.arm in ("srdrone","typefly"):
            return dict(self.initial,records=fresh) if self.calls==1 else dict(records=fresh)
        result=dict(records=fresh)
        if self.calls==1 and self.arm!="response":
            result.update(work=deepcopy(self.initial.get("work",[])))
        continuous=getattr(b,"continuous_camera",False)
        if self.calls<3 and not continuous:
            result.update(action=deepcopy(self.actions[self.calls-1]))
            return result
        known={v["object_id"]:v for v in data.get("records",[])}
        known.update({v["object_id"]:v for v in fresh})
        if continuous and set(known)!=set(self.results):
            # The original script has one absolute move for each side.
            # Re-enter only those instructions whose records are absent
            # in this request. Never look at masks, notices or future reads.
            for view,move in zip(self.ordinary_path,self.actions):
                if self.schema[view] not in known:
                    act=dict(type="record") if shown[ids[-1]]==view else deepcopy(move)
                    return dict(result,action=act)
            return dict(result,action=dict(type="record"))
        if set(known)!=set(self.results):
            if self.fault:
                return dict(result,action=dict(type="record"))
            raise ValueError("No ordinary continuation for remaining items")
        action=dict(type="submit") if shown[ids[-1]]==self.last else deepcopy(self.actions[1])
        return dict(result,action=action,report=dict(outcome="accepted",records=list(known.values())))


def paper(skills,method,interpreter,lead):
    from research.flexed_v8.baselines import SR,SR_SKILLS,TYPE
    skills.capture()
    data,images=skills.payload()
    q=skills.model
    if method=="srdrone":
        msg=skills.request(SR+"\n"+SR_SKILLS,data,images)
        skills.accept(msg,data)
        lib=bt_modules()
        xml=lib.require_valid_bt(msg["xml"])
        baselines.tree(lib.parse_xml(xml)[0][0],skills)
    else:
        parts=statements(q.initial["program"],True)
        pending=[]
        if lead:
            first=re.fullmatch(r"(v|i)\('([^']+)'\);",parts[0])
            if not first or not 0<=lead<6.:
                raise ValueError("Cannot verify the first streamed action")
            def early(end):
                q.env.now=end-lead
                _,bad=skills.step("v",[first[2].split(":")[0]])
                if bad:
                    raise ValueError("Early camera movement failed")
                if first[1]=="i":
                    pending.append(first[2])
            q.stream=early
        msg=skills.request(TYPE,data,images)
        skills.accept(msg,data)
        if pending:
            skills.probe(pending[0])
        interpreter.callback=skills.step
        interpreter.execute("")
        for fragment in parts[int(bool(lead)):]:
            if interpreter.execute(fragment).get("replan"):
                if getattr(q.env,"continuous_camera",False):
                    return skills.report()
                raise ValueError("No recorded MiniSpec recovery")
    return skills.report()


def operate(body,model,task,root,method,opts,hist,interpreter,lead):
    trace=Timeline(root/"timeline.jsonl")
    body.revisit_limits=opts
    def now():
        return body.now
    with ExitStack() as stack:
        for module in (native,baselines,material_execution):
            stack.enter_context(patch.object(module,"monotonic",now))
        stack.enter_context(patch.object(agent,"time",SimpleNamespace(monotonic=now,time=time)))
        stack.enter_context(patch.object(native,"ThreadPoolExecutor",lambda max_workers:SingleServer(model,max_workers)))
        stack.enter_context(patch.object(native,"wait",SingleServer.wait))
        from research.flexed_v8 import field_revisit
        before=field_revisit.select_refresh
        def charge(*args,**kw):
            start=wall()
            response=before(*args,**kw)
            end=wall()-start
            body.elapsed_checks.append(end)
            body.spans.append((body.now,body.now+end,"cpu","renewal"))
            body.now+=end
            return response
        stack.enter_context(patch.object(field_revisit,"select_refresh",charge))
        if getattr(body,"continuous_camera",False):
            from research.flexed_v8 import unsent
            evaluate=unsent.assess
            def quote(*args,**kw):
                start=wall()
                response=evaluate(*args,**kw)
                end=wall()-start
                body.elapsed_checks.append(end)
                body.spans.append((body.now,body.now+end,"cpu","unsent"))
                body.now+=end
                return response
            stack.enter_context(patch.object(unsent,"assess",quote))
            pending=native.Increment.pending
            def issue(client,*args,**kw):
                # The controlled server, like the serial interpreter,
                # sees the size of the actual issue before the service.
                model.group=len(client.issued_views)
                return pending(client,*args,**kw)
            stack.enter_context(patch.object(native.Increment,"pending",issue))
        if method in ("typefly","srdrone"):
            model.deadline_monotonic=now()+300.
            skills=baselines.Skills(body,task,root,model,trace,now())
            return paper(skills,method,interpreter,lead)
        options=dict(opts,require_write=True,isolate_refresh=True,notice_advance=True,
                     immediate_refresh=method=="eager",turn_if_needed=method=="pose",
                     observe_notice_only=method=="poll",compact=False)
        run="common" if method in ("response","common") else "flexed"
        report,_=native.run(body,task,root,lambda *args,**kw:None,300.,model=model,
                  trace=trace,method=run,history=hist,settings=options)
        return report
