"""Attach a two-view camera to the existing move / observe / decide loop.

Only an ordinary controller can issue the initial work. A dedicated camera
request has no action authority. Every next step is computed from accepted
rows, and abandoning the delegation restores normal GPT turns.
"""
from concurrent.futures import ThreadPoolExecutor,wait
from time import monotonic,perf_counter

from .attachments import shown_ids
from .departure import launch,Pending
from .mobile_baselines import read_instruction
from .native import Dispatch
from .paired_choice import authorize,certificate,decide,Window


class PairedWork:
    def __init__(self,loop):
        self.loop=loop
        self.robot=loop.robot
        self.book=loop.ledger
        self.plan=None
        self.group=()
        self.prior=()
        self.delayed=False
        self.priced=False
        self.bound_scope=None
        self.bound_task=None

    def stop(self,reason):
        self.robot.log("pair-handback",step=self.loop.step,reason=reason)
        self.group=()
        self.plan=None

    def valid(self):
        r=self.robot
        if (self.loop.options.get("ready_pair") or self.loop.options.get("retained_group")
                or self.loop.options.get("local_series") or self.loop.options.get("required_transit")
                or self.loop.options.get("split_survey")) and (
                not self.bound_scope or self.bound_scope!=r.timing_scope or
                not self.bound_scope.applies(self.bound_task,r)):
            return False
        return (self.plan and self.plan.epoch==r.epoch==self.book.epoch and r.fresh()
                and not self.book.conflict and not self.book.violations
                and r.scene["catalog"]["scene_conditions"].get("dynamic") is False)

    def frame(self,pending=False):
        r=self.robot
        m=self.loop.model
        return Window(r.active(),r.execution_deadline_monotonic-monotonic(),
                      r.motion_limit-r.flight.motion,m.request_budget.limit-m.calls,pending,
                      not getattr(r,"used_clarification",False))

    def check(self,frame,step):
        start=perf_counter()
        proof=certificate(self.plan,self.book.facts,self.delayed,frame,self.robot.flight.goals,self.loop.options)
        duration=perf_counter()-start
        if duration>self.loop.options["compute_ms"]/1000.:
            proof.update(ok=False,reason="calculation-limit")
        self.robot.log("selection",step=step,selected="continue" if proof["ok"] else "handback",
                       why="remaining-resources",proof=proof,compute_s=duration)
        return proof["ok"]

    def release(self):
        loop,r=self.loop,self.robot
        self.group=()
        self.prior=()
        if not self.plan:
            return []
        if not self.valid():
            self.stop("expired-or-conflicting")
            return []
        if (r.timing_scope and not self.priced and not self.book.facts and r.active()==self.plan.order[0]
                and loop.method=="flexed" and not loop.options.get("disable_grouping")
                and not loop.options.get("disable_experience")):
            from dataclasses import replace
            from .paired_choice import first_batch
            self.priced=True
            mark=perf_counter()
            at_start=self.frame()
            quote=first_batch(self.plan,at_start,self.book.schema,r.costs,loop.options,r.timing_scope,
                              delayed=self.delayed)
            if loop.options.get("split_survey"):
                from .split_survey import compare
                quote=compare(self,at_start,quote,mark)
            if quote.get("changed"):
                live=self.frame()
                check=quote.get("proof",{})
                if (not self.valid() or self.book.facts or live.at!=self.plan.order[0] or
                        not check.get("ok") or check["seconds"]>live.seconds or
                        check["motion"]>live.motion or check["sends"]>live.sends or
                        quote.get("set_deferred") and not (self.plan.delay and r.timing_scope.defer) or
                        quote.get("selected") in ("together","split") and not r.timing_scope.combine):
                    quote.update(changed=False,selected=quote["preferred"],why="changed-before-collection")
                else:
                    self.plan=replace(self.plan,batch=quote["selected"]=="together",
                                      split_at=quote.get("split_at",0),
                                      follow=quote.get("return_order",self.plan.follow))
                    if quote.get("set_deferred"):
                        self.delayed=True
            r.log("selection",step=loop.step+1,stage="grouping",**quote)
        group=self.plan.next(self.book.facts,self.delayed)
        if (not group or r.active()!=group[0] or not self.check(self.frame(),loop.step+1)
                or not all(self.book.permits(k) for k in group)):
            self.stop("not-reachable-or-unfunded")
            return []
        self.group=group
        # The original loop will take the last picture. Earlier pictures
        # retain their actual frame IDs, poses and camera timestamps.
        for target in group[1:]:
            if not loop.held:
                loop.held=r.observe()
            loop.archive()
            if not self.valid() or not self.book.permits(target):
                self.stop("stale-during-collection")
                break
            r.move(target)
        items,loop.releases=loop.releases,[]
        self.prior=tuple(row["image_id"] for row in items)
        return items

    def question(self,data,images):
        ids=shown_ids(data)
        wanted=self.prior+(data["current_image_id"],)
        if (not self.valid() or len(ids)!=len(images) or len(set(ids))!=len(ids)
                or not set(wanted)<=set(ids) or len(wanted)!=len(self.group)
                or self.robot.active()!=self.group[-1] or self.plan.next(self.book.facts,self.delayed)!=self.group):
            return None
        meta={r["image_id"]:r for r in data["recent_images"]}
        selected=[images[ids.index(k)] for k in wanted]
        schema=self.book.schema
        if getattr(schema,"pair_sources",False):
            q=schema.questions(self.group,wanted)
        else:
            from .mobile_baselines import probe_questions
            q=probe_questions(self.group,wanted)
        payload=dict(data,recent_images=[meta[k] for k in self.prior],question_photos=q)
        if shown_ids(payload)!=list(wanted):
            return None
        return read_instruction(schema),payload,selected

    def ordinary(self,model,data,images,execute,trace):
        loop,r=self.loop,self.robot
        relation=loop.options.get("relation_binding") and getattr(self,"allow_offer",False)
        with trace.measure("model_request",loop.step,image_id=data["current_image_id"]):
            if loop.step>1 and r.timing_scope and not relation:
                reply=model.request(loop.ordinary_system,data,images)
            else:
                reply=model.request(loop.system,data,images)
        if loop.step==1 or relation:
            t=perf_counter()
            if relation:
                from .task_constraints import bind_relation
                bound=bind_relation(r,reply,data.get("authorized_task"),typed=loop.options.get("typed_guards",False),
                                    width_preference=loop.options.get("width_preference") is True)
                # A missing adjunct keeps the normal path. A decline,
                # rejected proposal, or revoked offer ends solicitation.
                self.allow_offer=isinstance(reply,dict) and "work" not in reply and not reply.get("report")
                if perf_counter()-t>=loop.options["compute_ms"]*.001:
                    bound=None
                self.plan,self.delayed=bound if bound else (None,False)
                if self.plan and (loop.options.get("retain_explicit") or loop.options.get("retained_group")):
                    from dataclasses import replace
                    # The new policy may fill an unspecified physical order,
                    # never alter an issued after_survey list. Omission alone
                    # is not an independent authority to reorder a user task.
                    self.plan=replace(self.plan,advisory_follow=False,
                         follow_implicit=bool(self.plan.follow_implicit and r.timing_scope
                                              and r.timing_scope.independent_follow))
                status=("confirmed" if bound else "omitted" if self.allow_offer else
                        "declined" if isinstance(reply,dict) and reply.get("work") is None else "inconsistent")
                meta=({"deferred_at_entry":self.delayed} if loop.options.get("width_preference") else {})
                r.log("relation-response",step=loop.step,status=status,visible=len(self.book.facts),**meta)
            elif r.timing_scope:
                if loop.options.get("material_schedule"):
                    from .task_constraints import partial_plan as compile_plan
                else:
                    from .task_constraints import compile_plan
                self.plan=compile_plan(r,reply,data.get("authorized_task"))
            else:
                self.plan=authorize(r,reply)
            if self.plan and (loop.options.get("ready_pair") or loop.options.get("retained_group")
                              or loop.options.get("local_series") or loop.options.get("required_transit")
                              or loop.options.get("split_survey")):
                self.bound_task=data.get("authorized_task")
                self.bound_scope=r.timing_scope
            r.log("pair-delegation",accepted=bool(self.plan),compute_s=perf_counter()-t,
                  order=self.plan.order if self.plan else (),follow=self.plan.follow if self.plan else (),
                  advisory=bool(self.plan and self.plan.advisory_follow),
                  batch=self.plan.batch if self.plan else None)
        if not isinstance(reply,dict) or not isinstance(reply.get("action"),dict):
            return reply,None
        act=reply["action"]
        records=self.book.verified_records(reply.get("report"))
        if records is not None and r.fresh():
            if act.get("type")=="move" and r.resolve(act.get("goal"))=="H":
                return self.finish(reply,execute)
            if act.get("type")=="submit" and r.active()=="H":
                return dict(reply,report=dict(reply["report"],records=records)),None
        return reply,None

    def finish(self,decision,execute):
        r=self.robot
        if not self.book.permits("H") or not r.fresh():
            return decision,None
        fb=execute(decision["action"])
        if not fb.get("ok") or r.active()!="H" or not r.fresh():
            self.stop("failed-home")
            return decision,fb
        rows=list(self.book.rows.values())
        r.log("standing-finish",step=self.loop.step,count=len(rows))
        return dict(decision,action={"type":"submit"},report=dict(outcome="accepted",records=rows)),None

    def price_pending(self,frame,known,future,task,signal):
        """At most one new quote when the median matching historical
        completion passes without a response. Both quotes share 40 ms.
        No extra dispatch, polling, or forecast of the actual return.
        """
        from dataclasses import replace
        from statistics import median
        loop,r=self.loop,self.robot
        total=0.
        for count in range(2):
            t=monotonic()
            quote=decide(self.plan,known,self.delayed,
                         replace(frame,seconds=min(frame.seconds,r.execution_deadline_monotonic-t)),
                         self.book.schema,r.costs,loop.options,t-signal.sent_at)
            total+=quote["compute_s"]
            budget=loop.options["compute_ms"]/1000.
            if total>=budget:
                quote.update(selected="wait",why="calculation-limit")
            if (not r.timing_scope or count or quote["selected"]!="wait" or quote["why"]!="preserve"
                    or task.done()):
                return quote,t+budget-(total-quote["compute_s"])
            ages=[v["duration"] for v in r.costs.prior.get("two_views",[]) if
                  v["field"]==quote["field"] and v["n"]==len(self.group)]
            if not ages:
                return quote,t+budget
            pivot=signal.sent_at+median(ages)
            if pivot<=monotonic() or pivot>=r.execution_deadline_monotonic:
                return quote,t+budget
            r.log("selection",step=loop.step,recheck_at=pivot,**quote)
            wait([future],timeout=max(0.,pivot-monotonic()))
            if task.done() or not self.valid() or r.ledger.facts!=known:
                return None,t

    def during(self,ask,model,frame,known):
        r,loop=self.robot,self.loop
        step=loop.step
        signal=Dispatch()
        model.dispatch_signal=signal
        target=None
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future=pool.submit(ask)
                while not future.done() and not signal.wait(.005):
                    pass
                task=Pending(loop,future)
                def pending():
                    return not task.done()
                if signal.is_set() and pending():
                    choice,expires=self.price_pending(frame,known,future,task,signal)
                    if choice is None:
                        return future.result(),None
                    candidate=choice.get("target")
                    if choice["selected"]!="wait":
                        if not pending() or not r.single_leg(candidate) or not self.valid() or self.book.facts!=known:
                            choice.update(selected="wait",why="changed-or-unavailable")
                    r.log("selection",step=step,**choice)
                    if (choice["selected"]!="wait" and choice["proof"]["ok"]
                            and monotonic()<expires and pending()):
                        proof=dict(choice["proof"],valid_until=expires)
                        if (frame.sends-1==model.request_budget.limit-model.calls
                                and proof["sends"]<=frame.sends and r.ledger.facts==known):
                            issued,_=launch(loop,task,lambda:r.move(candidate,single=True),
                                    proof=proof,event="advance",step=step,site=candidate,
                                    origin=frame.at,selected=choice["selected"],sent=signal.sent_at)
                            if issued:
                                target=candidate
                                # Recheck after the physical arrival. The
                                # response may already have arrived in transit.
                                if pending() and self.valid():
                                    loop.held=r.observe()
                                self.delayed=choice["delayed"]
                return future.result(),target
        finally:
            model.dispatch_signal=None

    def on_receipt(self,origin,early,destination):
        """Try legal continuations from the actual pose, never a predicted one."""
        from .receipt_choice import reconsider
        r,b,loop=self.robot,self.book,self.loop
        mode=loop.options.get("resolved_timing")
        if (mode not in ("direct","adaptive") or loop.method!="flexed" or not r.timing_scope
                or not self.valid() or self.delayed or self.group!=(origin,)
                or not r.timing_scope.parallel or r.active()!=early or destination=="H"
                or not b.permits(destination) or not b.permits(early)
                or loop.held and loop.held[0]["key"]!=early):
            return "restore"
        known=b.facts
        mark=monotonic()
        query=reconsider(self.plan,known,origin,self.frame(),r.costs,loop.options,
                         direct=r.single_leg(destination),
                         defer=mode=="adaptive" and r.timing_scope.defer)
        query.update(compute_s=monotonic()-mark,stage="returned")
        if (query["compute_s"]>=loop.options["compute_ms"]*.001 or r.active()!=early
                or not self.valid() or b.facts!=known or not b.permits(destination)):
            query.update(selected="restore",why="expired-or-changed")
        r.log("selection",step=loop.step,**query)
        return query["selected"]

    def restore(self,origin):
        r=self.robot
        self.loop.held=None
        if r.active()!=origin:
            r.log("restore-after-advance",step=self.loop.step,site=origin)
            r.move(origin)

    def decide(self,model,data,images,execute,trace):
        loop,r,b=self.loop,self.robot,self.book
        if not self.group:
            return self.ordinary(model,data,images,execute,trace)
        # A metered clarification may have consumed a separate service slot.
        # All subsequent dispatch guards use the actual call number.
        if r.timing_scope:
            loop.step=model.calls+1
        question=self.question(data,images)
        frame=self.frame(pending=True)
        if not question or not self.check(frame,loop.step):
            self.stop("unbound-pictures-or-expired-budget")
            return self.ordinary(model,data,images,execute,trace)
        def ask():
            with trace.measure("model_request",loop.step,image_id=question[1]["question_photos"][-1]["image_id"]):
                return model.request(*question)
        known=b.facts
        if (self.plan.advance and loop.method=="flexed" and
                (not getattr(self,"historical",None) or loop.options.get("schedule_historical"))):
            answer,early=self.during(ask,model,frame,known)
        else:
            answer,early=ask(),None
        if r.timing_scope and self.valid():
            from .task_constraints import repair
            def clarify(prompt,subset,pictures):
                with trace.measure("model_request",model.calls+1,image_id=subset["question_photos"][-1]["image_id"]):
                    return model.request(prompt,subset,pictures)
            answer=repair(r,model,question[1:],answer,clarify)
        receipt={q["view"]:q["image_id"] for q in question[1]["question_photos"]}
        if (not self.valid() or r.packet_ok!=(model.calls,True)
                or not isinstance(answer,dict) or set(answer)!={"records"}
                or any(b.rows.get(k,{}).get("evidence_image_id")!=pic for k,pic in receipt.items())):
            self.stop("missing-or-inconsistent-observations")
            if early and r.fresh():
                self.restore(frame.at)
            retained=[b.rows[k] for k,pic in receipt.items() if k in b.rows and k not in b.conflict
                      and b.rows[k]["evidence_image_id"]==pic]
            return dict(action={"type":"record"},records=retained),dict(ok=False,
                   note="Resume normal control. Only valid observations retained.",
                   missing=[item.name for item in b.outstanding])
        records=[b.rows[k] for k in self.group]
        if hasattr(self,"reprice_released"):
            self.reprice_released(early,data.get("authorized_task"))
        nxt=self.plan.next(b.facts,self.delayed)
        dest=nxt[0] if nxt else "H"
        if early and hasattr(self,"saved_group") and self.saved_group(nxt,early):
            # The first field is already photographed. Stay at the
            # second position and bind that exact historical ID on release.
            dest=early
        if hasattr(self,"settle"):
            early=self.settle(early,dest)
        if early and dest!=early:
            policy=self.on_receipt(frame.at,early,dest)
            if policy=="postpone":
                self.delayed=True
                nxt=self.plan.next(b.facts,True)
                dest=nxt[0]
            elif policy=="here-first":
                nxt=self.plan.next(b.facts,self.delayed)
                if nxt!=(early,):
                    raise ValueError("Unverified local continuation")
                dest=early
            elif policy=="release-stored":
                dest=early
            elif policy=="direct":
                loop.held=None
            else:
                self.restore(frame.at)
        if getattr(self,"historical",None) and dest!=r.active():
            loop.held=None
        if not b.permits(dest) or not r.fresh() or dest=="H" and not self.plan.finish:
            self.stop("ordinary-completion-required")
            return dict(action={"type":"record"},records=records),None
        if self.delayed and nxt and nxt[0] in self.plan.order:
            direct=self.plan.next(b.facts,False)
            if direct!=nxt:
                r.log("postponed",step=loop.step,site=direct[0],until="after-primary")
        action=dict(type="move",goal=dest)
        result=dict(records=records,action=action)
        r.log("pair-follow",step=loop.step,served=list(self.group),next=dest,early=early,
              remaining=[item.name for item in b.outstanding])
        if dest=="H":
            return self.finish(result,execute)
        if dest==early:
            return result,dict(ok=True,**r.snapshot())
        return result,None
