"""Incremental V8 adapter to the project's autonomous observation/action loop.

Only a prior, validated ordinary reply can offer work. The runner supplies
neither the case identifier nor the referee fields. A new action is committed
at a motion boundary, never from the model answer still being generated.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import pi,dist
from threading import Event
from time import monotonic

from experiments.task_attack.agent import run_agent
from experiments.task_attack.runtime import append_json,write_json
from experiments.flexible_execution.adapters.original_controller import upstream
from .evidence import Ledger,Photo,HEADINGS,heading,inspect_contract
from .room_policy import select
from .prompts import ADDENDUM


class Increment:
    def __init__(self,backend,task,root,history,settings,method,system):
        self.backend,self.root=backend,root
        self.task=task
        self.origin=backend.snapshot()
        self.history=history
        self.settings=settings
        self.method=method
        self.contract=inspect_contract(task)
        self.ledger=Ledger(self.contract,self.version()) if self.contract and self.version() else None
        self.prompt=system+(ADDENDUM if self.ledger else "")
        if settings.get("compact") and self.ledger:
            self.prompt+=("""
为减少重复输出，reason、note 和 memory 可省略。只写本次新记录和必要的 action。保留 work 提议。
若决定提交本次与之前所有已由照片支持的记录，无需抄写旧字段，可用
"action":{"type":"submit"},"records":[本次新记录],"report":{"outcome":"accepted","include_verified":true}。
此写法只对已完整解决的要求有效。终态未到仍须移动，允许给出到位才提交的上述报告。发现疑问请保留普通检查能力。
""")
        self.held=None
        self.prices=defaultdict(list)
        self.signature=sha256(task.encode()).hexdigest()
        self.active=False
        self.services=0
        self.failures=0
        self.disabled=False
        self.recent_costs=[]
        self.serial=0
        self.receipt_overhead=[]

    def version(self):
        info=self.backend.scene.get("catalog",{}).get("scene_conditions",{})
        return info.get("state_version") if info.get("dynamic") is False else None

    def log(self,kind,**fields):
        append_json(self.root/"flex.jsonl",dict(event=kind,t=monotonic(),**fields))

    def at(self,pose):
        return heading(pose["yaw"],self.origin["yaw"])

    def goal(self,v):
        return {**self.origin["position"],"yaw":self.origin["yaw"]+HEADINGS[v]*pi/2}

    def location(self):
        return self.at(self.backend.snapshot())

    def observe(self):
        if self.held:
            obs,geometry,epoch=self.held
            if self.version()==epoch and self.location()==self.at(obs):
                self.held=None
                self.log("held-source-used",digest=sha256(obs["data"]).hexdigest(),capture=obs["ros_stamp"])
                return obs,geometry
            self.save_unused()
        t=monotonic()
        out=self.backend.observe()
        self.prices["photo"].append(monotonic()-t)
        return out

    def save_unused(self):
        if self.held is None:
            return
        obs,_,epoch=self.held
        self.held=None
        self.serial+=1
        name="onboard_hold_%04d"%self.serial
        blob=obs["data"]
        (self.root/(name+".jpg")).write_bytes(blob)
        write_json(self.root/(name+".json"),{**{k:v for k,v in obs.items() if k!="data"},
                  "image_id":name,"sha256":sha256(blob).hexdigest()})
        self.log("held-source-unused",name=name,epoch=epoch)

    def travel(self,desired):
        source=self.location()
        if source==desired:
            return True
        t=monotonic()
        try:
            self.backend.move(self.goal(desired))
        except (ValueError,TimeoutError,RuntimeError) as exc:
            self.log("movement-failed",origin=source,target=desired,kind_of_error=type(exc).__name__)
            self.disabled=True
            return False
        duration=monotonic()-t
        self.prices[source+desired].append(duration)
        ok=self.location()==desired
        if not ok or duration>self.settings["turn_limit"]*abs(HEADINGS[source]-HEADINGS[desired]):
            self.disabled=True
        self.log("measured-arrival",origin=source,target=desired,elapsed=duration,ok=ok)
        return ok

    def photos(self,payload,images,epoch):
        ids=[r["image_id"] for r in payload["recent_images"]]+[payload["current_image_id"]]
        by_id={r["image_id"]:r for r in payload["view_history"]}
        if len(ids)!=len(images) or len(set(ids))!=len(ids):
            raise ValueError("Invalid image mapping")
        attachments=[]
        for key,img in zip(ids,images):
            m=by_id[key]
            attachments.append(Photo(key,self.at(m),sha256(img["data"]).hexdigest(),m["capture_ros"],epoch))
        return attachments

    def state(self,model,n,elapsed=0):
        return dict(remaining=max(0,model.deadline_monotonic-monotonic()),
                    sends=model.request_budget.limit-model.calls+(1 if elapsed else 0),
                    images=n,elapsed=elapsed)

    def decide(self,view,model,n,elapsed=0):
        t0=monotonic()
        state=self.state(model,n,elapsed)
        self.ledger.expire(t0)
        option=select(self.ledger,view,self.history,self.prices,state,self.settings,self.method)
        if self.disabled or self.ledger.epoch!=self.version():
            option.update(selected="wait",why="invalidated")
        self.log("decision",state=state,location=view,obligations=[r.name for r in self.contract.remaining(self.ledger.facts)],
                 available=sorted(self.ledger.facts),offered=sorted(q.name for q in self.ledger.offers),
                 epoch=self.ledger.epoch,**option)
        # Verify the wall budget after *all* local bookkeeping.
        if monotonic()-t0>self.settings["compute_ms"]/1000:
            option.update(selected="wait",why="elapsed-wall-budget")
            self.log("dispatch-aborted",reason=option["why"])
        self.recent_costs.append(monotonic()-t0)
        return option

    def pending(self,model,request,option,view,images):
        signal=Event()
        model.dispatch_signal=signal
        plan=option["tail"]
        target=plan["target"]
        with ThreadPoolExecutor(max_workers=1) as pool:
            result=pool.submit(request)
            try:
                while not result.done() and not signal.wait(.005):
                    if monotonic()>=model.deadline_monotonic:
                        break
                began=monotonic()
                if (signal.is_set() and not result.done() and self.version()==self.ledger.epoch
                        and self.location()==view and not self.disabled
                        and model.deadline_monotonic-began>=option["proof"]["advance"]["bound"]-self.settings["check_limit"]):
                    self.log("during-service",service=model.calls,target=target,origin=view,return_only=plan["return_only"])
                    if self.travel(target) and not result.done() and not plan["return_only"] and not self.disabled:
                        # A response may have arrived while moving. Check before each exposure.
                        if self.version()==self.ledger.epoch:
                            t=monotonic()
                            if not result.done():
                                try:
                                    obs,geo=self.backend.observe()
                                    self.prices["photo"].append(monotonic()-t)
                                    self.held=(obs,geo,self.version())
                                    self.log("pending-capture",actual_view=self.at(obs),capture=obs["ros_stamp"],
                                             service=model.calls,sha256=sha256(obs["data"]).hexdigest())
                                except (TimeoutError,ValueError,RuntimeError) as exc:
                                    self.disabled=True
                                    self.log("capture-error",cause=type(exc).__name__)
                    if not result.done():
                        self.log("await-handoff",elapsed=monotonic()-began,location=self.location())
                return result.result()
            finally:
                model.dispatch_signal=None

    def __call__(self,model,payload,images,*,execute,trace,step,image_sha256):
        t0=monotonic()
        epoch=self.version()
        view=self.location()
        ledger=self.ledger
        option={"selected":"wait"}
        bound=None
        if ledger and epoch==ledger.epoch and not self.disabled and view:
            snapshots=self.photos(payload,images,epoch)
            if not snapshots or snapshots[-1].view!=view or snapshots[-1].digest!=image_sha256:
                self.disabled=True
            else:
                # Physical source registration is separate from authorizing a service.
                bound=ledger.bind(snapshots,t0,epoch)
                if bound:
                    option=self.decide(view,model,len(images))
        if option["selected"]=="defer" and self.version()==epoch and view==self.location():
            target=option["tail"]["target"]
            self.log("defer-unsent",photo=payload["current_image_id"],released=bound["allowed"],target=target)
            # Let the real native action loop execute a prior GPT-offered move.
            # No invented findings and no dummy service are introduced.
            return {"reason":"FlexED: postpone the unsent interpretation to the next permitted view.",
                    "memory":payload["memory"],"action":{"type":"move","goal":self.goal(target)}},None
        if bound:
            self.log("bound-service",binding=bound,task_sha256=self.signature,step=step,
                     model="gpt-6.1-terra",effort=model.effort,option=option["selected"])
        def request():
            with trace.measure("model_request",step,image_sha256=image_sha256):
                return model.request(self.prompt,payload,images)
        self.services+=1
        if option["selected"]=="advance":
            decision=self.pending(model,request,option,view,len(images))
        else:
            decision=request()
        arrive=monotonic()
        if not isinstance(decision,dict) or bound is None:
            return decision,None
        if self.version()!=epoch:
            self.disabled=True
            self.save_unused()
            self.log("epoch-invalidated",step=step)
            # Never apply a stale action or register an old fact.
            return {"action":{"type":"submit"},"report":{"outcome":"incomplete","records":[],
                    "summary":"World changed during the observation."}},None
        accepted=ledger.accept(bound,decision,arrive,self.version())
        actual=self.location()
        self.log("service-return",step=step,accepted=accepted,origin=view,actual=actual,
                 conflicts=sorted(ledger.conflict),receipt_clock=arrive,
                 remaining=[q.name for q in self.contract.remaining(ledger.facts)])
        action=decision.get("action") or {}
        report=decision.get("report")
        kind=action.get("type")
        if (isinstance(report,dict) and report.get("include_verified") is True
                and report.get("outcome")=="accepted" and "records" not in report
                and self.settings.get("compact") and kind in ("submit","move")):
            # Exactly the model-requested receipt set. A compact output never
            # turns an unrecognized or incomplete report into a complete one.
            assembled={**report,"records":[dict(object_id=q.name,facts={"visible":ledger.facts[q.name]},
                        evidence_image_id=ledger.sources[q.name][0]) for q in self.contract.work
                        if q.name in ledger.facts and q.permits("report",ledger.facts)]}
            ok=ledger.report_ready(assembled)
            self.log("receipt-reference",step=step,ok=ok)
            if ok:
                report=assembled
                decision={**decision,"report":assembled}
            elif kind=="submit":
                return {"action":{"type":"submit"},"report":{"outcome":"incomplete","records":[],
                        "summary":"Referenced records were incomplete or conflicted."}},None
        self.receipt_overhead.append(monotonic()-arrive)
        if kind=="submit" and actual==view:
            return decision,None
        desired=None
        if kind=="move":
            goal=action.get("goal") or {}
            try:
                if dist([goal[k] for k in "xyz"],[self.origin["position"][k] for k in "xyz"])<=.02:
                    desired=self.at(goal)
            except (TypeError,KeyError,ValueError):
                desired=None
        if (kind=="move" and desired==self.contract.finish and ledger.report_ready(report)
                and self.location() in HEADINGS):
            # A complete original draft may be submitted only after the final measured turn.
            if self.travel(desired) and self.location()==desired and self.version()==epoch:
                self.log("measured-draft",destination=desired,reported=True)
                return {**decision,"action":{"type":"submit"}},None
        if actual!=view:
            if self.held and not any(q.view==actual and q.permits("read",ledger.facts)
                    for q in self.contract.remaining(ledger.facts)):
                self.save_unused()
                if not ledger.report_ready(report):
                    self.travel(view)
                    self.log("unreleased-recovery",step=step,at=self.location())
                    if self.location()==view:
                        return decision,None
            if kind=="submit" and actual==self.contract.finish and ledger.report_ready(report):
                return decision,None
            if desired==actual and self.location()==actual:
                self.log("already-arrived",step=step,view=actual)
                return decision,{"ok":True,**self.backend.snapshot()}
            # The earlier action was computed from a different pose. Keep
            # already verified fields, never execute stale relative motion.
            self.log("rebind-after-move",step=step,old=kind,actual=self.location())
            if kind=="submit" and ledger.report_ready(report):
                if self.travel(self.contract.finish) and self.version()==epoch:
                    return decision,None
            valid=[r for r in decision.get("records",[]) if r.get("object_id") in accepted]
            return {**decision,"records":valid,"action":{"type":"observe"}}, {"ok":True,
                "note":"Prior action rechecked after authorized turn. Continue at measured pose.",**self.backend.snapshot()}
        return decision,None


def run(backend,task,root,event,timeout,*,model,trace,method,history,settings):
    started=monotonic()
    adapter=Increment(backend,task,root,history,settings,method,upstream().SYSTEM)
    try:
        return run_agent(backend,task,root,event,timeout,model=model,trace=trace,episode_started=started,
                         decision_pipeline=adapter,observe_next=adapter.observe)
    finally:
        adapter.save_unused()
        adapter.log("summary",enabled=bool(adapter.ledger),services=adapter.services,
                    local_decision_ms=[t*1000 for t in adapter.recent_costs],
                    receipt_ms=[t*1000 for t in adapter.receipt_overhead],disabled=adapter.disabled)
