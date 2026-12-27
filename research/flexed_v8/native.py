"""Incremental V8 adapter to the project's autonomous observation/action loop.

Only a prior, validated ordinary reply can offer work. The runner supplies
neither the case identifier nor the referee fields. A new action is committed
at a motion boundary, never from the model answer still being generated.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,wait
from hashlib import sha256
from math import pi,dist
from threading import Event
from time import monotonic

from experiments.task_attack.agent import run_agent
from experiments.task_attack.runtime import append_json,write_json
from experiments.flexible_execution.adapters.original_controller import upstream
from .evidence import Ledger,Photo,HEADINGS,heading,inspect_contract,pending_mentions
from .room_policy import select,next_check,deferred_at_receipt
from .release import propose as after_receipt,price_offer
from .prompts import ADDENDUM
from .field_changes import Notices,LostTask


class Dispatch(Event):
    """The transport signals only on an actual single reserved send."""
    def set(self):
        self.sent_at=monotonic()
        super().set()


class Increment:
    def __init__(self,backend,task,root,history,settings,method,system):
        self.backend,self.root=backend,root
        self.task=task
        self.origin=backend.snapshot()
        self.history=history
        self.settings=settings
        self.method=method
        self.turn=getattr(backend,"view_degrees",90)
        self.contract=inspect_contract(task,self.turn)
        self.ledger=Ledger(self.contract,self.version()) if self.contract and self.version() else None
        self.original_prompt=system
        self.prompt=system+(ADDENDUM if self.ledger else "")
        if settings.get("register_early") and self.ledger:
            # Replace the former move-only hint. A record-first answer is
            # often the only opportunity to announce a conditional dependency.
            self.prompt=self.prompt.replace("当你要移动时，可在同一 JSON 的 work 中简记所有仍要检查的工作",
                "首次普通回包只要任务未完成，无论 action 为 record 还是 move，尽量在同一 JSON 的 work 中登记你已理解的全部后续工作，包含未触发的条件项。只登记任务关系，不提前回答。明确到位方式时按平常自主决策")
        if settings.get("compact") and self.ledger:
            self.prompt+=("""
为减少重复输出，reason、note 和 memory 可省略。只写本次新记录和必要的 action。保留 work 提议。
若决定提交本次与之前所有已由照片支持的记录，无需抄写旧字段，可用
"action":{"type":"submit"},"records":[本次新记录],"report":{"outcome":"accepted","include_verified":true}。
此写法只对已完整解决的要求有效。终态未到仍须移动，允许给出到位才提交的上述报告。发现疑问请保留普通检查能力。
""")
        if settings.get("native_memory"):
            if settings.get("compact") or settings.get("register_early"):
                raise ValueError("Native memory contrast requires the unmodified system text")
            self.prompt=self.original_prompt
        self.held=None
        self.prices=defaultdict(list)
        self.signature=sha256(task.encode()).hexdigest()
        self.services=0
        self.disabled=False
        self.stop_scheduling=False
        self.joint_intent=None
        self.recent_costs=[]
        self.serial=0
        self.receipt_overhead=[]
        self.branch_motion=None
        self.watch=Notices.bind(backend,self.ledger,task,self.log)
        self.exposure_begins={}
        self.renewal=None

    def update(self):
        if self.watch:
            return self.watch.refresh(monotonic())

    def submission(self,report,records,step):
        if (report.get("outcome")=="accepted" and self.watch and
                not self.watch.admit(report,self.location(),monotonic())):
            self.log("expired-submission",step=step)
            return "Recheck the changed material and required final orientation."

    def version(self):
        info=self.backend.scene.get("catalog",{}).get("scene_conditions",{})
        if hasattr(self.backend,"evidence_scene_epoch"):
            return self.backend.evidence_scene_epoch()
        return info.get("state_version") if info.get("dynamic") is False else None

    def log(self,kind,**fields):
        append_json(self.root/"flex.jsonl",dict(event=kind,t=monotonic(),**fields))

    def at(self,pose):
        return heading(pose["yaw"],self.origin["yaw"],self.turn)

    def goal(self,v):
        return {**self.origin["position"],"yaw":self.origin["yaw"]+HEADINGS[v]*pi*self.turn/180}

    def location(self):
        return self.at(self.backend.snapshot())

    def observe(self):
        self.update()
        if self.held:
            obs,geometry,epoch=self.held
            valid=not self.watch or any(q.view==self.at(obs) and
                self.exposure_begins.get(obs["ros_stamp"],-1.)>self.ledger.after.get(q.name,-1.)
                and q.permits("photo",self.ledger.facts)
                for q in self.contract.remaining(self.ledger.facts))
            if valid and self.version()==epoch and self.location()==self.at(obs):
                self.held=None
                self.log("held-source-used",digest=sha256(obs["data"]).hexdigest(),capture=obs["ros_stamp"])
                return obs,geometry
            self.save_unused()
        t=monotonic()
        out=self.backend.observe()
        if self.watch:
            self.exposure_begins[out[0]["ros_stamp"]]=t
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
        self.update()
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
            attachments.append(Photo(key,self.at(m),sha256(img["data"]).hexdigest(),m["capture_ros"],epoch,
                                     began=self.exposure_begins.get(m["capture_ros"])))
        return attachments

    def state(self,model,n,elapsed=0):
        return dict(remaining=max(0,model.deadline_monotonic-monotonic()),
                    sends=model.request_budget.limit-model.calls+(1 if elapsed else 0),
                    images=n,elapsed=elapsed)

    def decide(self,view,model,n,elapsed=0,started=None):
        t0=monotonic() if started is None else started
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

    def pending(self,model,request,option,view,images,wake=None):
        if self.watch or self.settings.get("require_write"):
            from .material_execution import WrittenDispatch
            signal=WrittenDispatch()
        else:
            signal=Dispatch()
        model.dispatch_signal=signal
        with ThreadPoolExecutor(max_workers=1) as pool:
            result=pool.submit(request)
            try:
                while not result.done() and not signal.wait(.005):
                    if monotonic()>=model.deadline_monotonic:
                        break
                if not signal.is_set() or result.done():
                    return result.result()
                began=signal.sent_at
                if self.watch and option["selected"]!="advance" and not wake:
                    from .field_revisit import reconsider
                    return reconsider(self,model,result,signal,view,images,monotonic,wait)
                if self.watch and self.update()!=self.issued_generation:
                    return result.result()
                if wake is not None:
                    # No polling of the answer or speculative second request.
                    # If a receipt wins the race, hand it to the original loop.
                    self.log("pending-timer",delay_s=wake,service=model.calls)
                    wait([result],timeout=max(0.,min(began+wake,model.deadline_monotonic)-monotonic()))
                    if (result.done() or self.location()!=view or self.disabled
                            or self.version()!=self.ledger.epoch):
                        return result.result()
                    option=self.decide(view,model,images,monotonic()-began)
                    if result.done() or option["selected"]!="advance":
                        return result.result()
                plan=option["tail"]
                target=plan["target"]
                if (not result.done() and self.version()==self.ledger.epoch
                        and (not self.watch or self.update()==self.issued_generation)
                        and self.location()==view and not self.disabled
                        and model.deadline_monotonic-monotonic()>=option["proof"]["advance"]["bound"]-self.settings["check_limit"]):
                    if plan.get("branch"):
                        self.branch_motion=(option["branch_order"],plan["branch"])
                    self.log("during-service",service=model.calls,target=target,origin=view,return_only=plan["return_only"])
                    if self.travel(target) and not result.done() and not plan["return_only"] and not self.disabled:
                        # A response may have arrived while moving. Check before each exposure.
                        if (self.version()==self.ledger.epoch
                                and (not self.watch or self.update()==self.issued_generation)):
                            t=monotonic()
                            if not result.done():
                                try:
                                    obs,geo=self.backend.observe()
                                    if self.watch:
                                        self.exposure_begins[obs["ros_stamp"]]=t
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
        self.issued_generation=self.update()
        self.preexisting=set(self.ledger.facts) if self.watch else set()
        before_updates=dict(self.ledger.after) if self.watch else {}
        t0=monotonic()
        epoch=self.version()
        view=self.location()
        ledger=self.ledger
        option={"selected":"wait","why":"native-continuation"}
        bound=None
        if ledger and epoch==ledger.epoch and not self.disabled and view:
            snapshots=self.photos(payload,images,epoch)
            if not snapshots or snapshots[-1].view!=view or snapshots[-1].digest!=image_sha256:
                self.disabled=True
            else:
                # Physical source registration is separate from authorizing a service.
                bound=ledger.bind(snapshots,t0,epoch)
                if bound and not self.stop_scheduling and not (self.watch and self.settings.get("isolate_refresh")):
                    option=self.decide(view,model,len(images),started=t0)
        if self.watch:
            if not bound or self.watch.ledger.unbound:
                raise LostTask("Missing active observation contract")
            self.issued_views={view}
            payload=self.watch.payload(payload,t0)
            if getattr(self.backend,"continuous_camera",False):
                present=ledger.photos[payload["current_image_id"]]
                due=[q for q in ledger.contract.remaining(ledger.facts) if q.view==view]
                if due and any(q.name in ledger.after and not ledger.usable(present,q,t0) for q in due):
                    self.joint_intent=None
                    self.log("crossed-exposure",step=step,view=view)
                    if (not getattr(self.backend,"renew_once",False) or self.disabled
                            or not all(q.permits("photo",ledger.facts) for q in due)
                            or model.request_budget.limit<=model.calls or
                            model.deadline_monotonic-t0<self.settings["shutter_limit"]+
                                                       self.settings["service_limit"]):
                        raise LostTask("No valid exposure at issue")
                    return {"action":{"type":"observe"},"memory":""},None
        joint=self.joint_intent
        self.joint_intent=None
        continuous=(self.watch and getattr(self.backend,"continuous_camera",False)
                    and getattr(self.backend,"renew_once",False)
                    and getattr(self.backend,"stationary_refresh",False))
        if (not joint and continuous and self.settings.get("unsent_mode") and bound
                and not self.stop_scheduling and not self.disabled and self.method=="flexed"):
            from .unsent import assess
            state=self.state(model,len(images))
            price=assess(ledger,payload["current_image_id"],t0,state,self.settings,
                         self.history,self.prices,self.settings["unsent_mode"])
            if price.get("items"):
                self.log("unsent-price",step=step,**price)
                if (self.update()==price["generation"] and self.location()==view and
                        state["sends"]==model.request_budget.limit-model.calls and
                        monotonic()-t0<self.settings["compute_ms"]*.001):
                    option=price
                    if price["selected"]=="defer":
                        self.joint_intent={k:price[k] for k in
                            ("origin","destination","items","source","digest","generation")}
                        self.joint_intent.update(terminal_pair=True)
                else:
                    self.log("unsent-expired",step=step)
        if joint:
            usable=bool(bound and view==joint["destination"]
                        and set(joint["items"])<=set(bound["allowed"])
                        and bound["attachments"].get(joint["source"])==joint["digest"]
                        and self.version()==epoch)
            if "generation" in joint:
                from .unsent import bind_group
                requests=bind_group(joint,ledger,payload["current_image_id"],bound,t0) if usable else None
                usable=bool(requests)
                if usable:
                    self.issued_views.update(q["view"] for q in requests)
                    payload=dict(payload,question_photos=requests,read_now=joint["items"])
            self.log("mixed-bound",step=step,usable=usable,items=joint["items"])
            if not usable:
                joint=None
                self.stop_scheduling=True
            # Once a merge has physically started, the next model turn is
            # owed. Never defer that same service a second time.
            option={"selected":"wait","why":"committed-read"}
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
                prompt=self.prompt if bound else self.original_prompt
                if joint and "generation" in joint:
                    prompt+="\n请按 question_photos 对应的照片逐项判读，无法确定的仍须留空。保留原任务的行动与报告要求。"
                return model.request(prompt,payload,images)
        self.services+=1
        wake=next_check(option,self.history,self.settings) if bound and not self.disabled and not self.stop_scheduling else None
        self.branch_motion=None
        if option["selected"]=="advance" or wake is not None or (self.watch and self.method=="flexed"):
            decision=self.pending(model,request,option,view,len(images),wake)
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
        changed=self.update()!=self.issued_generation
        prior_offers=set(ledger.offers)
        before=set(ledger.facts)
        accepted=ledger.accept(bound,decision,arrive,self.version())
        actual=self.location()
        self.log("service-return",step=step,accepted=accepted,origin=view,actual=actual,
                 conflicts=sorted(ledger.conflict),receipt_clock=arrive,
                 remaining=[q.name for q in self.contract.remaining(ledger.facts)])
        if self.watch and changed:
            from .field_changes import disturbed
            changed=disturbed(ledger,self.preexisting,bound["attachments"],before_updates)
        if self.watch and not changed and getattr(self.backend,"continuous_camera",False):
            # A prior exposure may have been revoked during the last turn,
            # before this service was issued. Do not erase the outstanding
            # recheck merely because the service itself saw no notification.
            changed=any(q.name in ledger.after and any(
                p.view==q.view and p.clock<=ledger.after[q.name] for p in ledger.photos.values())
                for q in ledger.contract.remaining(ledger.facts))
        if self.watch and (changed or self.renewal):
            # A stale move/submit cannot retire a changed requirement.
            # In the bounded camera contract the remeasurement is already
            # mandatory. Use only offers predating the in-flight reply.
            from .field_revisit import rejoin
            self.joint_intent=None
            self.branch_motion=None
            adjustment=rejoin(self,decision,accepted,prior_offers,actual,step,model)
            if adjustment is not None:
                return adjustment
        if (self.settings.get("native_memory") and step==1 and len(ledger.receipts)==1
                and len(ledger.photos)==1 and actual==view and not ledger.unbound and not ledger.conflict):
            mentioned=pending_mentions(self.contract,ledger.facts,decision,set(accepted)-before,view)
            if mentioned:
                ledger.offers.update(mentioned)
                self.log("memory-proposal",step=step,fields=sorted(w.name for w in mentioned),
                         origin=view,source=payload["current_image_id"])
        if joint:
            sources=[joint["source"],payload["current_image_id"]]
            obtained=[key for key,source in zip(joint["items"],sources)
                      if key in accepted and ledger.sources[key][0]==source]
            complete=len(obtained)==len(sources)==len(joint["items"])
            self.log("mixed-return",step=step,expected=joint["items"],obtained=obtained,complete=complete)
            if not complete:
                self.stop_scheduling=True
                # Preserve all supported fields. The certificate explicitly
                # reserves a recheck of the first location and a final read.
                if (joint["items"][0] not in obtained and actual==view and not ledger.unbound
                        and self.version()==epoch and not ledger.conflict):
                    self.log("mixed-recover",step=step,origin=joint["origin"])
                    self.receipt_overhead.append(monotonic()-arrive)
                    return {**decision,"action":{"type":"move","goal":self.goal(joint["origin"])}},None
                if (joint.get("terminal_pair") and actual==view and not ledger.unbound
                        and self.version()==epoch and not ledger.conflict):
                    self.log("mixed-recover",step=step,origin=view)
                    # Only the destination field is missing. Keep the verified
                    # source and require a fresh destination frame.
                    self.receipt_overhead.append(monotonic()-arrive)
                    return {**decision,"action":{"type":"observe"}},None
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
        if (self.settings.get("mixed_at_receipt") and not self.disabled and not self.stop_scheduling
                and actual==view and kind=="record" and not report):
            candidate=deferred_at_receipt(ledger,view,decision,set(accepted)-before,self.history,
                self.prices,self.state(model,len(images)),self.settings,self.method,arrive)
            if candidate:
                self.log("mixed-decision",step=step,**candidate)
                duration=monotonic()-arrive
                if (candidate["branch_order"]=="D" and self.version()==epoch and self.location()==view
                        and duration<self.settings["compute_ms"]/1000):
                    dest=candidate["tail"]["target"]
                    self.joint_intent=dict(items=candidate["allowed_pair"],origin=view,destination=dest,
                                           source=candidate["source"],digest=candidate["source_hash"])
                    if candidate.get("terminal_pair"):
                        self.joint_intent["terminal_pair"]=True
                    self.receipt_overhead.append(duration)
                    self.log("mixed-move",step=step,**self.joint_intent)
                    return {**decision,"action":{"type":"move","goal":self.goal(dest)}},None
                if duration>=self.settings["compute_ms"]/1000:
                    self.log("mixed-aborted",step=step,reason="elapsed-wall-budget")
        if (self.settings.get("receipt_activation") and not self.disabled and not self.stop_scheduling and actual==view
                and self.method not in ("common","without-activation")):
            proposal=after_receipt(ledger,decision,view,prior_offers,set(accepted)-before)
            if proposal:
                offer=price_offer(proposal,view,self.contract.finish,self.state(model,len(images)),
                                  self.settings,self.history)
                self.log("release-decision",step=step,proposed=proposal,**offer)
                if (offer["selected"]=="release" and not self.disabled and self.location()==view
                        and self.version()==epoch and monotonic()-arrive<self.settings["compute_ms"]/1000):
                    self.receipt_overhead.append(monotonic()-arrive)
                    self.log("activate-released-work",step=step,target=proposal["view"],fields=proposal["open"])
                    return {**decision,"action":{"type":"move","goal":self.goal(proposal["view"])}},None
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
        if actual!=view and self.branch_motion:
            order,branch=self.branch_motion
            trigger=branch["trigger"]
            known=trigger in accepted and trigger in ledger.facts
            # The indivisible movement is already paid for. Use the measured
            # pose and only a newly bound answer to decide what remains.
            self.log("branch-arrival",order=order,pose=actual,origin=view,known=known,
                     owed=ledger.facts[trigger] is branch["wanted"] if known else None)
            if not known or ledger.conflict or ledger.unbound:
                self.save_unused()
                # A missed answer ends this speculative schedule, not the
                # evidence ledger or the shared receipt-reference protocol.
                self.stop_scheduling=True
                if actual and not ledger.unbound and self.version()==epoch:
                    self.travel(view)
                return {**decision,"action":{"type":"observe"}},dict(ok=self.location()==view,
                    note="Gate unresolved. Recheck the original view and all remaining items.",**self.backend.snapshot())
            if (order=="P" and actual==branch["optional"] and ledger.facts[trigger] is not branch["wanted"]
                    and self.version()==epoch and not self.disabled):
                self.save_unused()
                rest=self.contract.remaining(ledger.facts)
                if (rest and all(r.view==branch["required"] and r in prior_offers
                           and r.permits("move",ledger.facts) and r.permits("photo",ledger.facts) for r in rest)):
                    self.log("branch-skip",pose=actual,remaining=[r.name for r in rest])
                    return {**decision,"action":{"type":"move","goal":self.goal(branch["required"])}},None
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
    try:
        return bound_run(backend,task,root,event,timeout,model=model,trace=trace,method=method,
                         history=history,settings=settings,started=started)
    except LostTask:
        report=dict(outcome="incomplete",records=[],summary="No active scene binding")
        write_json(root/"report.json",report)
        return report,dict(calls=model.calls,model_wall_seconds=model.wall_seconds,
                           end_reason="scope-ended",episode_wall_seconds=monotonic()-started)


def bound_run(backend,task,root,event,timeout,*,model,trace,method,history,settings,started):
    adapter=Increment(backend,task,root,history,settings,method,upstream().SYSTEM)
    setup_ms=(monotonic()-started)*1000
    if setup_ms>settings["compute_ms"]:
        adapter.stop_scheduling=True
        adapter.log("setup-budget-exceeded",milliseconds=setup_ms)
    try:
        return run_agent(backend,task,root,event,timeout,model=model,trace=trace,episode_started=started,
                         decision_pipeline=adapter,observe_next=adapter.observe,
                         submit_guard=adapter.submission if adapter.watch else None)
    finally:
        adapter.save_unused()
        adapter.log("summary",enabled=bool(adapter.ledger),services=adapter.services,setup_ms=setup_ms,
                    local_decision_ms=[t*1000 for t in adapter.recent_costs],
                    receipt_ms=[t*1000 for t in adapter.receipt_overhead],disabled=adapter.disabled,
                    reverted=adapter.stop_scheduling)
