"""One ordinary GPT action loop with receipts, local exposures and delayed reads."""
from concurrent.futures import ThreadPoolExecutor,wait
from dataclasses import replace
from time import monotonic,perf_counter

from .attachments import shown_ids
from .conditional_choice import Prefix,local_order,reserve,select
from .conditional_material import Source
from .departure import launch,Pending
from .mobile_baselines import probe_questions,read_instruction
from .native import Dispatch
from .paired_execution import PairedWork


class WrittenDispatch:
    """Observe the transport's local write receipt before any intervention.

    A failed connection spends one attempt without releasing motion.
    The elapsed age uses the post-write part of each historical sample.
    The whole cost of future services still includes setup. The signal proves
    a local write only. Remote acceptance and interpretation are separate.
    """
    def __init__(self):
        from threading import Event
        self.bound=Event()
        self.attempt=None
        self.written_at=None

    def on_reservation(self,at,read_submission):
        if self.attempt is not None:
            raise ValueError("One departure signal per reserved job")
        self.attempt=at,read_submission
        self.bound.set()

    def is_set(self):
        if self.written_at is None and self.bound.is_set():
            start,read=self.attempt
            stamp=read()
            if type(stamp) in (float,int) and 0<=start<=stamp<=monotonic():
                self.sent_at=start
                self.written_at=stamp
        return self.written_at is not None

    def wait(self,timeout):
        if self.is_set():
            return True
        if self.bound.is_set():
            # The transport owns the write clock. Only poll when waiting
            # for that timestamp; no request, retries or look-ahead.
            from time import sleep
            sleep(timeout)
        else:
            self.bound.wait(timeout)
        return self.is_set()


class MaterialWork(PairedWork):
    """The physical camera may advance independently of the semantic service.

    A saved photo remains private until it is actually due. Its exposure
    ID never changes. The current view at a different pose is *not* sent
    with the remote request or misrepresented as the older observation.
    """
    def __init__(self,loop):
        super().__init__(loop)
        self.saved=None
        self.historical=None
        self.last_view=None
        self.ready_here=None
        self.attached_group=None
        self.question_order=()
        self.allow_offer=True
        self.completed_primary={}

    def discard(self,why):
        if self.saved:
            src,_=self.saved
            self.robot.log("unused-material",step=self.loop.step,site=src.site,exposure=src.token,why=why)
        self.saved=None

    def stop(self,reason):
        self.allow_offer=False
        self.attached_group=None
        self.discard(reason)
        self.historical=None
        super().stop(reason)

    def observed(self,item):
        self.last_view=(self.robot.flight.motion,item)
        return item

    def current(self):
        """On a remote turn no fresh current image is requested from the model."""
        r,loop=self.robot,self.loop
        if not loop.held and self.last_view:
            motion,item=self.last_view
            if (motion==r.flight.motion and item[0]["key"]==r.active() and item[0]["epoch"]==r.epoch
                    and r.fresh() and r.may_capture(r.active())):
                loop.held=item
        if not loop.held:
            loop.held=r.observe()
        if loop.held[0]["key"]!=r.active() or not r.fresh():
            raise RuntimeError("Current view no longer bound to the physical station")
        return self.observed(loop.held)

    def check(self,frame,step):
        r=self.robot
        start=perf_counter()
        limit=start+self.loop.options["compute_ms"]*.001
        tours={self.plan.route(self.book.facts,w,self.delayed) for w in self.plan.active_bits(self.book.facts)}
        source=self.historical or self.saved
        available=(source[0].site,) if source and source[0].check(
            self.robot,source[1],for_read=True) else ()
        proof=reserve(tours,frame,self.robot.flight.goals,self.loop.options,
                      stored=available,
                      historical=bool(self.historical),until=limit)
        replacement=None
        scope=getattr(r,"timing_scope",None)
        opt=self.loop.options
        if (not proof["ok"] and opt.get("certify_implicit") and self.loop.method=="flexed"
                and not frame.pending and not self.delayed and not source and not self.loop.held
                and not self.book.facts and not self.group and self.valid() and scope and scope.defer
                and proof["reason"]!="calculation-limit" and perf_counter()<limit):
            from .receipt_swap import alternate_reserve
            replacement=alternate_reserve(self.plan,frame,r.flight.goals,opt,until=limit)
            if replacement:
                refreshed=self.frame()
                candidate=replacement["proof"]
                if (not self.valid() or self.book.facts or self.loop.held or self.saved or self.historical
                        or r.timing_scope!=scope or refreshed.at!=frame.at or refreshed.sends!=frame.sends
                        or refreshed.repair_available!=frame.repair_available or refreshed.motion!=frame.motion
                        or refreshed.seconds<candidate["seconds"] or perf_counter()>=limit):
                    replacement=None
                else:
                    replacement["rejected"]=proof
                    proof=candidate
        duration=perf_counter()-start
        if perf_counter()>=limit:
            proof.update(ok=False,reason="calculation-limit")
        if replacement and proof["ok"]:
            self.plan=replace(self.plan,follow=replacement["order"])
            self.robot.log("certified-alternative",step=step,**replacement)
        self.robot.log("selection",step=step,stage="remaining",selected="continue" if proof["ok"] else "handback",
                       why="remaining-resources",proof=proof,compute_s=duration)
        return proof["ok"]

    def saved_group(self,group,at):
        """One prior exposure + the remaining *already granted* group.

        There must be exactly one remaining question. This optimization
        cannot examine an unreturned condition or defer an unrelated
        first operation. The ordinary return reserve is unchanged.
        """
        r,b,p=self.robot,self.book,self.plan
        if (not self.loop.options.get("retained_group") or not self.saved or not self.valid()
                or self.loop.releases or not p.combine_follow or not p.follow_implicit or p.named
                or not p.delay or not self.delayed or not r.timing_scope.combine
                or not r.timing_scope.independent_follow
                or not 2<=len(group)<=4 or group[1]!=at or at!=r.active()
                or not set(p.order)<=set(b.facts) or set(group)!={q.name for q in b.outstanding}
                or not all(b.permits(k) and r.may_capture(k) for k in group)
                or any(p.route(b.facts,w,self.delayed)!=(group,) for w in p.active_bits(b.facts))):
            return False
        src,item=self.saved
        return bool(src.site==group[0] and src.check(r,item,for_read=True))

    def release_saved_group(self,group):
        r,loop=self.robot,self.loop
        self.group=group
        if not self.check(self.frame(),loop.step+1) or not self.saved_group(group,r.active()):
            self.stop("invalid-group-reserve")
            return []
        src,item=self.saved
        now=loop.held
        loop.held=item
        loop.archive()
        loop.held=now
        picture=loop.releases[-1]["image_id"]
        self.attached_group=(src,item,picture)
        self.saved=None
        for target in group[2:]:
            if not loop.held:
                loop.held=r.observe()
            loop.archive()
            if not self.valid() or not self.book.permits(target) or not r.may_capture(target):
                self.stop("changed-group-authority")
                loop.releases=[]
                return []
            r.move(target)
        views,loop.releases=loop.releases,[]
        self.prior=tuple(v["image_id"] for v in views)
        r.log("group-material-released",step=loop.step+1,site=src.site,current=r.active(),
              exposure=src.token,photo=picture,group=group,captured=src.available)
        return views

    def release(self):
        """Register a released historical image with the original evidence journal."""
        self.historical=None
        self.attached_group=None
        self.ready_here=None
        if self.loop.options.get("measured_details"):
            from .detail_timing import offer
            offer(self)
        if not self.saved or not self.plan:
            return super().release()
        loop,r,b=self.loop,self.robot,self.book
        src,item=self.saved
        group=self.plan.next(b.facts,self.delayed)
        if self.saved_group(group,r.active()):
            return self.release_saved_group(group)
        if group!=(src.site,):
            if not any((src.site,) in self.plan.route(b.facts,w,self.delayed)
                       for w in self.plan.active_bits(b.facts)):
                self.discard("unneeded")
            return super().release()
        if not self.valid() or not src.check(r,item,for_read=True) or loop.releases:
            self.stop("unreleased-or-invalid-retained-material")
            return []
        self.group=group
        self.historical=self.saved
        if not self.check(self.frame(),loop.step+1):
            self.stop("insufficient-remote-reserve")
            return []
        current=loop.held
        loop.held=item
        loop.archive()
        loop.held=current
        self.saved=None
        views,loop.releases=loop.releases,[]
        self.prior=(views[0]["image_id"],)
        r.log("material-released",site=src.site,step=loop.step+1,exposure=src.token,
              photo=self.prior[0],current=r.active(),captured=src.available)
        return views

    def question(self,data,images):
        if not self.historical:
            if self.attached_group:
                src,item,pic=self.attached_group
                ids=shown_ids(data)
                if (not self.valid() or not src.check(self.robot,item,for_read=True)
                       or not self.robot.timing_scope.combine or data.get("authorized_task")!=self.bound_task
                       or not self.group or self.group[0]!=src.site or len(self.group)<2
                       or self.prior[:1]!=(pic,) or ids.count(pic)!=1 or len(images)!=len(ids)
                       or data.get("current_image_id")==pic or images[ids.index(pic)]["data"]!=item[0]["data"]
                       or not all(self.book.permits(k) for k in self.group)):
                    return None
            question=super().question(data,images)
            order=self.question_order
            if ((self.loop.options.get("retained_group") or self.loop.options.get("uniform_group_views"))
                    and self.plan and self.plan.combine_follow
                    and set(self.group)<=set(self.plan.follow) and not order):
                # Both reordered and unchanged groups use the exact same
                # attachment roles. Never label an early exposure "current".
                order=self.plan.follow
            if (not question or not order or len(self.group)<2
                    or not set(self.group)<=set(order)):
                return question
            # Collect the adjacent optional image first, but keep the
            # proposed question order and exact attached IDs. All are
            # now historical observations; no false current label.
            from experiments.task_attack.model import observation_attachment
            prompt,payload,packets=question
            by_site={q["view"]:(q,img) for q,img in zip(payload["question_photos"],packets)}
            rows=[by_site[k] for k in order if k in by_site]
            meta={v["image_id"]:v for v in data["view_history"]}
            if len(rows)!=len(self.group) or not set(shown_ids(payload))<=set(meta):
                return None
            amended=dict(payload,question_photos=[q for q,_ in rows],
                         recent_images=[meta[q["image_id"]] for q,_ in rows])
            amended.pop("current_image_id",None)
            packets=[observation_attachment(q["image_id"],img["data"],current=False) for q,img in rows]
            return prompt,amended,packets
        src,item=self.historical
        r,b=self.robot,self.book
        ids=shown_ids(data)
        key=self.prior[0]
        # A receipt can arrive in flight, before the current exposure.
        # Reprice here, after both IDs exist, without taking another photo.
        if self.loop.options.get("ready_pair") and not self.ready_here:
            from .ready_pair import candidate
            if (not self.valid() or self.bound_task!=data.get("authorized_task") or
                    not self.bound_scope.applies(data.get("authorized_task"),r)):
                return None
            pair=candidate(self)
        else:
            pair=None
        if pair:
            # Keep both real IDs and the actual current pose. The shared
            # sensor projection verifies the bytes and both authorizations.
            from .scalar_read import enabled
            alt,here,quote=pair
            pending=alt.next(b.facts,self.delayed)
            now=data.get("current_image_id")
            if (not self.valid() or pending!=(src.site,here.site) or not self.loop.held
                    or not src.check(r,item,for_read=True)
                    or not here.check(r,self.loop.held,for_read=True)
                    or not r.timing_scope or not r.timing_scope.combine
                    or not r.timing_scope.applies(data.get("authorized_task"),r)
                    or not enabled(r,b.schema.second) or r.active()!=here.site
                    or len(ids)!=len(images) or ids.count(key)!=1 or ids.count(now)!=1 or key==now
                    or images[ids.index(key)]["data"]!=item[0]["data"]
                    or images[ids.index(now)]["data"]!=self.loop.held[0]["data"]):
                return None
            # Construct on a temporary view. A rejected packet may not
            # change the plan or leave an apparent change in the journal.
            from copy import copy
            draft=copy(self)
            draft.plan,draft.group=alt,pending
            job=PairedWork.question(draft,data,images)
            if job is None or not self.valid():
                return None
            self.plan,self.group,self.ready_here=alt,pending,here
            r.log("selection",stage="detail-grouping",step=self.loop.step,changed=True,**quote)
            return job
        if (not self.valid() or not src.check(r,item,for_read=True)
                or not r.timing_scope.applies(data.get("authorized_task"),r)
                or len(images)!=len(ids) or ids.count(key)!=1 or key==data.get("current_image_id")
                or self.plan.next(b.facts,self.delayed)!=self.group or self.group!=(src.site,)):
            return None
        selected=images[ids.index(key)]
        meta=[v for v in data["recent_images"] if v["image_id"]==key]
        if len(meta)!=1 or selected["data"]!=item[0]["data"]:
            return None
        q=getattr(b.schema,"questions",probe_questions)(self.group,self.prior)
        payload=dict(data,recent_images=meta,question_photos=q,geometry=r.snapshot())
        payload.pop("current_image_id",None)
        return (read_instruction(b.schema)+" 本次仅判读所附的历史实拍照片，按图号和原拍摄工位填写。当前位置不表示拍摄地点。",
                payload,[selected])

    def quote(self,known,frame,signal,stored=()):
        start=perf_counter()
        now=monotonic()
        r,loop=self.robot,self.loop
        if getattr(r,"staged",None):
            from .stage_pricing import pending
            return pending(self,known,frame,signal,stored,start,now)
        current=replace(self.frame(pending=True),sends=frame.sends)
        origin=getattr(signal,"written_at",signal.sent_at)
        if loop.options.get("use_older_clocks"):
            from .conditional_choice import role,reservation_basis
            field=role(self.plan,self.book.schema,self.group)
            if reservation_basis(r.costs.prior.get("two_views",()),field,len(self.group),loop.options):
                origin=signal.sent_at
        # Do not probe maps or issue a body action on speculative sites.
        allowed=tuple(k for k in r.flight.goals if k!="H" and r.may_capture(k))
        limit=start+loop.options["compute_ms"]*.001
        remote=frame.at if self.historical else None
        options=loop.options
        if "_pending_slot" in options:
            raise ValueError("A pending action clock cannot be supplied as configuration")
        if (getattr(r.flight,"event_bounds",None) is not None and not stored and remote is None
                and not self.plan.batch and not self.plan.split_at and len(self.group)==1
                and isinstance(signal,WrittenDispatch)):
            from .pending_slot import live_slot
            token=live_slot(r.flight,signal,options,now)
            if token:
                options=dict(options,_pending_slot=token)
        if (options.get("roster_tail") and self.plan.named and not stored and remote is None
                and getattr(signal,"written_at",None) is not None):
            from .finite_search import unique_remaining
            options=dict(options,remaining_proof=unique_remaining(self.plan,self.book,self.group))
        if options.get("local_series"):
            from .recent_pace import proposal
            options=proposal(self,signal,r.costs.prior.get("stage_series",()),options)
            if "current_samples" in options:
                origin=signal.written_at
        if options.get("ready_pair"):
            from .ready_pair import authorized
            options=dict(options,ready_pair_bound=authorized(self))
        quoted=self.plan
        if options.get("price_collection") and not stored and remote is None and not self.question_order:
            from .conditional_choice import known_collection
            quoted=known_collection(self.plan,self.group,self.delayed,known,current,self.book.schema,
                                    r.costs,options,allowed,limit)
        if self.plan.split_at and not known and not stored and not remote:
            from .split_survey import first_move
            result=first_move(self,current,known,now-signal.written_at,allowed,limit)
        else:
            result=select(quoted,known,self.delayed,current,self.book.schema,r.costs,options,
                          now-origin,allowed,stored=stored,until=limit,remote=remote)
        if options.get("required_transit") and not stored and not remote and quoted==self.plan:
            from .required_transit import propose
            result=propose(self,current,known,signal,result,options,limit,now)
        if quoted!=self.plan and result["selected"]!="W":
            original={self.plan.route(known,w,self.delayed) for w in self.plan.active_bits(known)}
            witness=reserve(original,current,r.flight.goals,options,until=limit)
            if not witness["ok"] or result.get("return_order"):
                result.update(selected="W",why="no-certified-original")
            else:
                result.update(physical_follow=quoted.follow,original_proof=witness)
        if remote is not None:
            result["remote_origin"]=remote
        result.update(compute_s=perf_counter()-start,at=current.at,preserved=list(stored),
                      setup_s=getattr(signal,"written_at",signal.sent_at)-signal.sent_at,
                      incumbent=dict(order=self.plan.order,follow=self.plan.follow,batch=self.plan.batch,
                                     combine=self.plan.combine_follow,delayed=self.delayed,
                                     group=self.group,visible=known,priority=self.plan.priority,
                                     immediate_follow=self.plan.immediate_follow))
        if perf_counter()>=limit:
            result.update(selected="W",why="calculation-limit")
        return result,now+max(0.,limit-start)

    def during(self,ask,model,frame,known):
        loop,r=self.loop,self.robot
        if self.saved:
            return ask(),None
        if self.historical and not self.ready_here:
            # The current view is not the historical question. Never
            # abandon a current picture that still has work to support.
            src,item=self.historical
            if (not src.check(r,item,for_read=True) or self.group!=(src.site,)
                    or frame.at!=r.active() or frame.at not in known
                    or loop.held and loop.held[0]["key"]!=frame.at):
                return ask(),None
        step=loop.step
        signal=WrittenDispatch() if loop.options.get("require_write") else Dispatch()
        # The service simulator needs only the issued width, never a hidden answer.
        signal.width=len(self.group)
        signal.sites=tuple(self.group)
        signal.collect_time=bool(loop.options.get("local_series"))
        model.dispatch_signal=signal
        target=None
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future=pool.submit(ask)
                while not future.done() and not signal.wait(.005):
                    pass
                task=Pending(loop,future)
                pivoted=False
                stored=()
                committed_until=None
                while (not self.ready_here and signal.is_set() and not task.done()
                       and self.valid() and self.book.facts==known):
                    choice,expires=self.quote(known,frame,signal,stored)
                    # This expiry belongs to the in-flight service and
                    # cannot be extended by a fresh quote after arrival.
                    bound=(choice.get("proof") or {}).get("slot_until")
                    if bound is not None:
                        committed_until=min(bound,committed_until) if committed_until is not None else bound
                    if committed_until is not None:
                        expires=min(expires,committed_until)
                    site=choice.get("target")
                    transit="via_pose" in choice
                    if transit:
                        from .required_transit import matched,move as transit_move
                    if choice["selected"]!="W":
                        if (task.done() or not self.valid() or r.ledger.facts!=known or r.active()!=choice["at"]
                                or not (matched(r,choice) if transit else r.single_leg(site)) or not r.may_capture(site)
                                or frame.sends-1!=model.request_budget.limit-model.calls
                                or choice["proof"]["sends"]>frame.sends or monotonic()>=expires):
                            choice.update(selected="W",why="changed-or-unavailable")
                    r.log("selection",step=step,stage="after-shutter" if stored else "pending",**choice)
                    if choice["selected"]=="W":
                        base=(signal.sent_at if choice.get("age_from")=="reservation"
                              else getattr(signal,"written_at",signal.sent_at))
                        pivot=base+(choice.get("pivot") or 0.)
                        if (not pivoted and choice["why"]=="preserve" and not task.done()
                                and monotonic()<pivot<r.execution_deadline_monotonic):
                            pivoted=True
                            wait([future],timeout=max(0.,pivot-monotonic()))
                            continue
                        break
                    proof=dict(choice["proof"],valid_until=expires)
                    command=(lambda:transit_move(r,choice,monotonic)) if transit else (lambda:r.move(site,single=True))
                    issued,arrived=launch(loop,task,command,proof=proof,event="advance",
                                 step=step,site=site,origin=r.active(),selected=choice["selected"],sent=signal.sent_at,
                                 local_write=getattr(signal,"written_at",None),
                                 **({"intermediate_for":choice["via_target"]} if transit else {}))
                    if not issued:
                        break
                    if transit:
                        if not arrived:
                            # Still at the send origin. Consume the first
                            # response exactly once before doing more work.
                            break
                        target=site
                        loop.held=None
                        r.log("intermediate-arrival",step=step,at=site,remaining=choice["via_target"])
                        break
                    if self.historical and not stored:
                        # The physical location has changed. The historical
                        # source remains attached to its immutable request.
                        loop.held=None
                    if stored:
                        # Source was checked before leaving. It is still
                        # private even if the answer arrived during movement.
                        self.saved=source,loop.held
                        loop.held=None
                        r.log("retained-material",step=step,site=source.site,exposure=source.token,at=site)
                    target=site
                    self.delayed=choice["delayed"]
                    if choice.get("physical_follow"):
                        self.question_order=self.plan.follow
                        self.plan=replace(self.plan,follow=choice["physical_follow"])
                    if choice.get("return_order"):
                        proposal=Prefix("G",(site,),self.delayed,tuple(choice["return_order"]),
                                        choice["selected"].endswith("-known"))
                        self.plan=local_order(self.plan,self.group,proposal,loop.options)
                        r.log("return-sweep",step=loop.step,order=self.plan.follow)
                    if choice["selected"].startswith("P"):
                        alt=local_order(self.plan,self.group,Prefix("P",(site,),self.delayed),loop.options)
                        if alt.follow!=self.plan.follow and alt.combine_follow and not self.question_order:
                            self.question_order=self.plan.follow
                        self.plan=alt
                        # Matched mechanism control. Keep this same flight
                        # but stop before the shutter. Never create a
                        # synthetic photograph or a second paid request.
                        if loop.options.get("movement_only"):
                            r.log("held-shutter",step=step,site=site)
                            break
                    if task.done() or not self.valid() or not r.may_capture(site):
                        break
                    try:
                        loop.held=r.observe()
                    except RuntimeError:
                        if task.done() and not r.may_capture(site):
                            break
                        raise
                    r.log("advance-photo",step=step,site=site,exposure=loop.held[0]["exposure"],
                          received=loop.held[0]["received"],selected=choice["selected"])
                    if (stored or self.loop.options.get("disable_second_leg")
                            or not choice["selected"].startswith("P") or task.done()
                            or not self.valid() or not r.may_capture(site)):
                        break
                    try:
                        source=Source.capture(r,loop.held)
                    except ValueError:
                        r.log("material-not-retained",site=site,step=step)
                        break
                    # A forecast of two steps never authorizes the second.
                    # Reprice from the new pose and the already paid shutter.
                    stored=(site,)
                    pivoted=False
                reply=future.result()
                if signal.collect_time:
                    from .recent_pace import eligible,receipt
                    elapsed=receipt(signal,getattr(model,"last_experiment_clock",None),
                                    monotonic(),step,r.packet_ok)
                    if (elapsed is not None and eligible(self) and not r.pending_confirmation
                            and isinstance(reply,dict) and set(reply)=={"records"}
                            and len(reply["records"])==1 and self.group[0] in self.book.rows
                            and reply["records"][0]==self.book.rows[self.group[0]]
                            and step not in self.completed_primary):
                        self.completed_primary[step]=elapsed
                        r.log("completed-primary-service",step=step,site=self.group[0],residual=elapsed)
                return reply,target
        finally:
            model.dispatch_signal=None

    def settle(self,early,destination):
        """The receiver has already applied the observation; update the plan."""
        r,b=self.robot,self.book
        if self.attached_group:
            src,_,pic=self.attached_group
            if b.rows[src.site]["evidence_image_id"]!=pic:
                raise ValueError("Stored exposure identity lost in receipt")
            r.log("consumed-material",step=self.loop.step,site=src.site,exposure=src.token,
                  photo=pic,at=r.active(),group_width=len(self.group))
            self.attached_group=None
        if self.historical:
            src,_=self.historical
            r.log("consumed-material",step=self.loop.step,site=src.site,
                  exposure=src.token,photo=b.rows[src.site]["evidence_image_id"],at=r.active())
        if self.saved:
            src,item=self.saved
            if early==destination and self.saved_group(self.plan.next(b.facts,self.delayed),early):
                return early
            if (destination==src.site and self.plan.next(b.facts,self.delayed)==(destination,)
                    and src.check(r,item,for_read=True)):
                return r.active()
            self.discard("not-due-after-actual-return")
        return early

    def reprice_released(self,early,task):
        """The verified answer, not an estimated last sign, unlocks this gate."""
        loop,b,r=self.loop,self.book,self.robot
        opt=loop.options
        from .dual_sensor import opposite
        dynamic=opt.get("release_geometry") is True
        if (dynamic and opt.get("retained_group") and self.saved and self.valid()
                and self.plan.combine_follow and self.saved[0].site in self.plan.follow
                and b.facts.get(opposite(self.saved[0].site)) is False
                and self.saved[0].site not in {q.name for q in b.outstanding}):
            # This event has rejected an earlier local picture. It is no
            # longer an obstacle to pricing the remaining released duties.
            self.discard("declined-before-pricing")
        retired=bool(dynamic and early and early==r.active() and early in self.plan.follow
                     and early not in b.facts and b.facts.get(opposite(early)) is False
                     and early not in {v.name for v in b.outstanding})
        arrival=bool(opt.get("arrival_exchange") and early and early==r.active()
                     and early not in b.facts and not retired and b.permits(early))
        if (not opt.get("schedule_released") or loop.method!="flexed"
                or (early or loop.held) and not (arrival or retired) or self.saved
                or self.historical or self.question_order and not dynamic or not self.valid()
                or not self.plan.follow_open or not r.timing_scope or not r.timing_scope.defer
                or not r.timing_scope.parallel or not r.timing_scope.applies(task,r)
                or not set(self.plan.order)<=set(b.facts) or len(b.outstanding)<2):
            return
        if self.plan.combine_follow and (not dynamic or not r.timing_scope.combine
                or not self.plan.follow_implicit or self.question_order and
                set(self.question_order)!=set(self.plan.follow)):
            return
        from .receipt_swap import order_released
        start=perf_counter()
        limit=start+opt["compute_ms"]*.001
        known=dict(b.facts)
        frame=self.frame()
        ready=tuple(v.name for v in b.outstanding)
        held=loop.held
        captured=None
        if arrival:
            if early not in ready or early not in self.plan.follow:
                return
            if held:
                try:
                    captured=Source.capture(r,held)
                except ValueError:
                    return
        def admitted():
            return (loop.held is held and (not captured or captured.check(r,held,for_read=True))
                    and all(b.permits(k) and r.may_capture(k) for k in ready))
        if not admitted():
            return
        quote=order_released(self.plan,known,self.delayed,frame,b.schema,r.costs,opt,
                             ready=ready,until=limit,arrived=early if arrival else None,
                             held=bool(held) and not retired,retired=early if retired else None)
        if quote["selected"]=="reorder":
            order=quote["order"]
            live=self.frame()
            if (not self.valid() or b.facts!=known or tuple(v.name for v in b.outstanding)!=ready
                    or not admitted() or self.saved or self.historical
                    or live.at!=frame.at or live.motion!=frame.motion or live.sends!=frame.sends
                    or live.repair_available!=frame.repair_available
                    or (order[0]!=early if arrival else not r.single_leg(order[0]))
                    or live.seconds<quote["proof"]["seconds"]
                    or not r.timing_scope.applies(task,r) or perf_counter()>=limit):
                quote.update(selected="hold-order",why="changed-or-expired",order=quote["before"])
            else:
                rest=tuple(k for k in self.plan.follow if k not in ready)
                if self.plan.combine_follow and not self.question_order:
                    self.question_order=self.plan.follow
                self.plan=replace(self.plan,follow=order+rest)
        r.log("selection",step=loop.step,stage="released-order",ready=ready,
              compute_s=perf_counter()-start,**quote)

    def reprice_at_stop(self,early,destination):
        """Try a local exchange after the ledger and actual pose are current."""
        loop,b,r=self.loop,self.book,self.robot
        opt=loop.options
        if (not opt.get("exchange_at_receipt") or not r.timing_scope or not r.timing_scope.defer
                or self.delayed or self.saved or self.historical or early!=r.active()
                or self.plan.next(b.facts,True)!=(early,) or early not in self.plan.order
                or destination not in self.plan.follow or not b.permits(early)
                or not r.may_capture(early) or not r.single_leg(destination)):
            return False
        from .receipt_swap import exchange
        start=perf_counter()
        deadline=start+opt["compute_ms"]*.001
        known=dict(b.facts)
        frame=self.frame()
        if loop.held:
            try:
                capture=Source.capture(r,loop.held)
                if capture.site!=early or not capture.check(r,loop.held,for_read=True):
                    return False
            except ValueError:
                return False
        quote=exchange(self.plan,known,frame,b.schema,r.costs,opt,held=bool(loop.held),until=deadline)
        if (perf_counter()>=deadline or not self.valid() or b.facts!=known
                or r.active()!=early or not b.permits(early) or not b.permits(destination)
                or self.frame().sends!=frame.sends):
            quote.update(selected="direct",why="changed-or-expired")
        r.log("selection",step=loop.step,stage="receipt-exchange",compute_s=perf_counter()-start,**quote)
        if quote["selected"]=="here-first":
            self.plan=replace(self.plan,priority=early)
            r.log("postponed",step=loop.step,site=destination,until="after-current",current=early)
            return True
        return False

    def on_receipt(self,origin,early,destination):
        r,b,loop=self.robot,self.book,self.loop
        if self.saved and self.saved[0].site==destination:
            return "release-stored"
        if not self.valid() or not b.permits(destination):
            return "restore"
        if self.reprice_at_stop(early,destination):
            return "here-first"
        if loop.held:
            # A confirmed local check may interrupt an early visit to
            # the next primary. Keep that primary only when it is actually
            # the following question on every allowed continuation.
            tours=[self.plan.route(b.facts,w,self.delayed) for w in self.plan.active_bits(b.facts)]
            if all(len(t)>1 and t[1]==(early,) for t in tours) and r.may_capture(early):
                try:
                    src=Source.capture(r,loop.held)
                    self.saved=src,loop.held
                    r.log("retained-material",step=loop.step,site=early,exposure=src.token,at=early)
                except ValueError:
                    r.log("material-not-retained",site=early,step=loop.step)
            if not self.saved:
                r.log("unused-material",step=loop.step,site=early,exposure=loop.held[0]["exposure"],
                      why="not-required-or-invalid")
        r.log("actual-continuation",step=loop.step,at=early,next=destination,ordinary=origin)
        return "direct"
