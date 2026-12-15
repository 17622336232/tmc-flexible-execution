"""Run the two-front sequence inside the normal GPT decision pipeline.

The next leg can cross the response time. The next request never can.
No candidate derives a D release from a camera observation alone.
"""
from hashlib import sha256
from time import monotonic,perf_counter

from .arrival import matches
from .mobile import shell
from .intent import local_grant
from .sweep import figures,paid


def boundary(loop):
    """First observable termination for this exact slot. No future clock."""
    for clock in (getattr(loop.model,"last_experiment_clock",None),loop.robot.return_boundary):
        if clock and clock[0]==loop.step and 0<clock[-1]<=monotonic():
            return clock[-1]
    return None


def earlier(loop,job):
    """Only a distinct, actually delivered photo can support deferral."""
    if not job.staged or not job.following():
        return False
    photo=job.staged[0][0]
    at=boundary(loop)
    k=job.following()[0]
    return bool(at and photo["key"]==k and k not in loop.ledger.facts
               and photo["epoch"]==loop.robot.epoch and job.opened<=photo["camera_begin"]<=photo["received"]<at
               and matches(photo,loop.robot.flight.goals[k]) and sha256(photo["data"]).hexdigest()==photo["sha256"])


def stable(loop,order,*,whole=False):
    r=loop.robot
    return (r.fresh() and not loop.ledger.violations and not loop.ledger.conflict
            and r.scene["catalog"]["scene_conditions"].get("dynamic") is False
            and loop.ledger.offer==order and (r.intent.on_survey if whole else r.intent.on_owed))


def spare(loop,item):
    """A second, genuinely distinct exposure while still at its origin."""
    r=loop.robot
    initial=item[0]
    if r.active()!=initial["key"] or not r.fresh() or initial["epoch"]!=r.epoch:
        raise RuntimeError("Stale camera state")
    sample=r.observe()
    photo=sample[0]
    if (photo["received"]<photo["camera_begin"] or photo["camera_begin"]<=initial["received"]
            or photo["ros_stamp"]<=max(photo["after"],initial["ros_stamp"])
            or photo["exposure"]==initial["exposure"] or photo["key"]!=initial["key"]
            or photo["epoch"]!=r.epoch or sha256(photo["data"]).hexdigest()!=photo["sha256"]
            or not matches(photo,r.flight.goals[photo["key"]])):
        raise RuntimeError("No distinct lawful exposure")
    r.log("sweep-spare",step=loop.step,site=photo["key"],original=initial["exposure"],
          exposure=photo["exposure"])
    return sample


class Booking:
    variable=False

    def current(self,loop):
        return loop.pair[2],loop.current_geometry
    def __init__(self,loop,state,proof):
        self.start=state
        self.proof=proof
        self.groups=tuple(tuple(v) for v in proof["packets"])
        self.i=0
        self.staged=[]
        self.backup={}
        self.lost=[]
        self.opened=0.
        self.cancelled=None
        self.plain=proof.get("revisit")
        if not self.plain:
            self.backup[state.at]=spare(loop,loop.held)
        else:
            loop.protected=3

    def valid(self,loop):
        if self.proof.get("tail",{}).get("conditional_pair"):
            from .detail_route import authorized
            if not authorized(loop.robot.intent):
                return False
        return (not self.cancelled and stable(loop,self.start.order,whole=self.proof.get("whole",False))
                and (not loop.options.get("reserve_terminal_order") or not self.start.local_detail
                     or local_grant(loop.options,loop.robot.intent)))

    def bound(self,loop,pending):
        r=loop.robot
        return paid(self.start,loop.options,self.proof,packet=self.i,now=r.execution_deadline_monotonic-monotonic(),
                    left=r.motion_limit-r.flight.motion,slots=loop.model.request_budget.limit-loop.model.calls,
                    pending=pending,ready=len(self.staged))

    def notice(self,loop,why):
        loop.robot.log("sweep-cancel",step=loop.step,packet=self.i,reason=why)
        self.cancelled=why

    def renew(self,loop):
        """Use actual slack to avoid future spare shots, never past failures."""
        from .mobile import State
        from .survey_reserve import reserve
        if self.lost or self.plain or not self.i or not loop.options.get("sweep_renew"):
            return
        start=perf_counter()
        r=loop.robot
        # The two frames already exist. Charge the imminent request by
        # deducting its slot, granting no elapsed service time.
        s=State(self.start.order,loop.ledger.facts,r.active(),0.,r.execution_deadline_monotonic-monotonic(),
                loop.model.request_budget.limit-loop.model.calls-1,3,r.motion_limit-r.flight.motion,
                local_detail=local_grant(loop.options,r.intent))
        other=reserve(s,loop.options,sent=True,committed=True)
        dt=perf_counter()-start
        changed=False
        if (other["ok"] and dt<=loop.options["compute_ms"]/1000.
                and other["seconds"]<r.execution_deadline_monotonic-monotonic()
                and other["motion"]<r.motion_limit-r.flight.motion and self.valid(loop)):
            self.plain=other
            loop.protected=3
            changed=True
        r.log("sweep-reprice",step=loop.step,compute_s=dt,proof=other,changed=changed)

    def before_question(self,loop,shown):
        if (self.valid(loop) and tuple(shown[:2])==self.groups[self.i] and not self.staged
                and self.bound(loop,False)["ok"] and loop.robot.active()==shown[1]):
            self.renew(loop)
            self.opened=monotonic()
            return True
        self.notice(loop,"changed-before-send")
        return False

    def following(self):
        return self.groups[self.i+1] if self.i+1<len(self.groups) else ()

    def pending(self,loop,future,signal,facts):
        """Act only against the definite, pre-dispatch offer and station list."""
        t0=perf_counter()
        r=loop.robot
        group=self.groups[self.i]
        following=self.following()
        proof=self.bound(loop,True)
        may=self.valid(loop) and proof["ok"] and facts==loop.ledger.facts
        if self.plain and self.plain["seconds"]>=r.execution_deadline_monotonic-monotonic():
            # A prolonged preparation can invalidate the newer bound.
            if self.groups[self.i][0] in self.backup and not self.lost:
                self.plain=None
            else:
                self.notice(loop,"late-setup")
                may=False
        elapsed=perf_counter()-t0
        if elapsed>loop.options["compute_ms"]/1000.:
            may=False
        hold=bool(self.variable and self.i==0 and following and loop.options.get("hold_sweep_start"))
        r.log("selection",step=loop.step,method=loop.method,at=group[-1],pending=[k.name for k in loop.ledger.outstanding],
              selected="defer" if may and following and not hold else "wait",proof=proof,
              age=monotonic()-signal.sent_at,target=following[0] if following else None,
              compute_s=elapsed,why=("held-first-leg" if hold else "scheduled-sweep") if may else proof["why"],
              preparation_s=signal.sent_at-self.opened)
        if not may:
            if not future.done() and not proof["ok"]:
                self.notice(loop,"dispatch-"+proof["why"])
            return
        strict=loop.options.get("strict_sweep_receipt")
        def live():
            return (not future.done() and self.valid(loop) and loop.ledger.facts==facts
                    and not loop.ledger.violations and not future.done()
                    and (not strict or boundary(loop) is None))
        if not live():
            return
        if not self.plain:
            self.backup[group[-1]]=spare(loop,self.current(loop))
        if hold:
            return
        if not following and self.variable and loop.options.get("packet_stage") and live():
            from .packet_stage import start
            start(loop,self,future,signal,facts)
            return
        for i,site in enumerate(following):
            if not live():
                break
            if (site in facts or not r.single_leg(site) or not loop.ledger.permits(site)
                    or not live()):
                break
            if i and not self.plain and following[i-1] not in self.backup:
                self.backup[following[i-1]]=spare(loop,self.staged[i-1])
            if not live():
                break
            if monotonic()-signal.sent_at>=loop.options["service_bound"]:
                break
            origin=r.active()
            if origin!=(group[-1] if i==0 else following[i-1]) or not live():
                break
            from .departure import launch
            if not launch(loop,future,lambda:r.move(site,single=True),
                    event="advance" if i==0 else "advance-followup",step=loop.step,origin=origin,
                    site=site,selected="defer",sent=signal.sent_at)[0]:
                break
            if strict and not live():
                # The flight is sunk. The new shutter can still be chosen
                # during prepare() if the actual reply allows it.
                r.log("sweep-arrival-held",step=loop.step,site=site,carried=len(self.staged))
                break
            self.staged.append(r.observe())

    def abandon(self,loop,reason):
        """Do not represent a discarded historical camera as a current one."""
        self.notice(loop,reason)
        r=loop.robot
        for obs,g in self.staged:
            r.log("sweep-unused",step=loop.step,site=obs["key"],exposure=obs["exposure"])
        self.staged=[]
        loop.sweep=None

    def answer(self,loop,reply,before,goal):
        """Return feedback only when a real continuation has been taken."""
        r=loop.robot
        action=reply.get("action") or {}
        group=self.groups[self.i]
        following=self.following()
        self.lost.extend(k for k in group if k not in loop.ledger.facts)
        if following and goal and goal.startswith("D"):
            must=(action.get("immediate") is True or loop.options.get("disable_sweep_deferral")
                  or (loop.options.get("strict_sweep_receipt") and not earlier(loop,self)))
            if must and loop.options.get("resume_paused_sweep"):
                from .survey_pause import pause
                if pause(self,loop,reply,before,goal):
                    return None
            if loop.options.get("disable_sweep_deferral"):
                self.abandon(loop,"no-deferral")
                return None
        granted=before.on_survey if self.proof.get("whole") else before.on_owed
        if (not self.valid(loop) or not granted or reply.get("report") or
                action.get("immediate") is True or len(self.lost)>3 or
                any(k in loop.ledger.facts for k in following)):
            self.abandon(loop,"changed-permission")
            return None
        if self.lost and self.plain:
            r.log("sweep-revisit-required",step=loop.step,due=list(self.lost))
        if not self.plain and group[-1] in self.lost and group[-1] not in self.backup:
            # Very fast response. The current actual pose must still match.
            if r.active()!=group[-1]:
                self.abandon(loop,"missing-reserve")
                return None
            self.backup[group[-1]]=spare(loop,self.current(loop))
        if not following:
            loop.sweep=None
            loop.protected=3-len(self.lost)
            loop.sweep_return=self.start.order
            if not self.lost:
                r.log("sweep-complete",step=loop.step,remaining=[v.name for v in loop.ledger.outstanding])
                return None
            # Explicit reinspection, a plan change and return instructions
            # are never converted into a reading of archived data.
            if action.get("type")=="record" and all(k in self.backup for k in self.lost):
                queue_repairs(loop,[self.backup[k] for k in self.lost],whole=self.proof.get("whole",False))
                loop.held=self.current(loop)
                return dict(ok=True,note="尚欠正面判读。请按实际备用照片逐项确认。",**r.snapshot())
            if action.get("type")=="record" and self.plain:
                # On a record-only response, the next outstanding survey
                # remains in the offered work. Revisit it physically.
                pending=next(k for k in reversed(self.start.order) if k in self.lost)
                if r.active()!=pending:
                    r.move(pending)
                r.log("sweep-revisit",step=loop.step,site=pending)
                return dict(ok=True,note="正面仍欠判读，已回到尚欠工位重新取证。",**r.snapshot())
            return None
        deferred=(goal and goal.startswith("D") and shell(goal) in loop.ledger.facts
                  and loop.ledger.permits(goal) and goal not in loop.ledger.facts and self.staged
                  and (not loop.options.get("strict_sweep_receipt") or earlier(loop,self)))
        if deferred and loop.options.get("resume_deferred_leg"):
            from .deferred_leg import plain_move
            if not plain_move(action):
                self.abandon(loop,"ambiguous-approach")
                return None
        if not (goal==following[0] or goal in following and self.staged
                or action.get("type")=="record" or deferred):
            self.abandon(loop,"new-controller-order")
            return None
        self.deferred=goal if deferred else None
        if deferred:
            r.log("postponed",step=loop.step,site=goal,now=r.active(),reason="confirmed-forward-sweep",
                  exposure=self.staged[0][0]["exposure"])
        self.i+=1
        self.prepare(loop)
        if self.cancelled:
            return None
        return dict(ok=not bool(deferred),note="延后已放行的读号，仍欠该次近拍。" if deferred else
                     "按原检查计划已到达下一组正面。",**r.snapshot())

    def prepare(self,loop):
        """Complete any part of the next pair that the response overtook."""
        r=loop.robot
        group=self.groups[self.i]
        m,p,a,h,c=figures(loop.options)
        t0=perf_counter()
        check=paid(self.start,loop.options,self.proof,packet=self.i,now=r.execution_deadline_monotonic-monotonic(),
                   left=r.motion_limit-r.flight.motion,slots=loop.model.request_budget.limit-loop.model.calls)
        missing=2-len(self.staged)
        check["motion"]+=m*missing
        check["seconds"]+=(p+c)*int(not self.plain and group[0] not in self.backup)+(m+p+c)*missing
        check["ok"]=(check["ok"] and check["seconds"]<r.execution_deadline_monotonic-monotonic()
                     and check["motion"]<r.motion_limit-r.flight.motion)
        if not check["ok"] or not self.valid(loop):
            self.abandon(loop,"unfunded-next-packet")
            return
        decision=perf_counter()-t0
        r.log("sweep-renew",step=loop.step+1,packet=self.i,carried=len(self.staged),proof=check,
              compute_s=decision)
        while len(self.staged)<2:
            site=group[len(self.staged)]
            if (not self.valid(loop) or not r.single_leg(site) or site in loop.ledger.facts):
                self.abandon(loop,"no-next-leg")
                return
            if self.staged and not self.plain and group[0] not in self.backup:
                self.backup[group[0]]=spare(loop,self.staged[0])
            if not self.valid(loop):
                self.abandon(loop,"changed-before-move")
                return
            r.move(site,single=True)
            self.staged.append(r.observe())
        first,last=self.staged
        if (first[0]["key"]!=group[0] or last[0]["key"]!=group[1] or r.active()!=group[1]
                or first[0]["received"]>=last[0]["camera_begin"] or loop.releases or loop.held
                or not self.valid(loop)):
            raise RuntimeError("Broken sequence of survey exposures")
        # Publication in the native observation archive comes after the
        # receipt. The two real shutter times remain their original times.
        loop.held=first
        loop.archive()
        first_id=loop.releases[-1]["image_id"]
        loop.held=last
        nxt=self.following()
        loop.pair=(dict(first[0],image_id=first_id),first[1],last[0],group+(nxt[0] if nxt else None,))
        loop.arrival_pair=dict(facts=loop.ledger.facts,intent=r.intent,calls=loop.model.calls)
        r.log("sweep-ready",step=loop.step+1,packet=self.i,group=group,source=first_id,
              exposures=[v[0]["exposure"] for v in self.staged])
        self.staged=[]
        if self.plain:
            # The previous rebooking charged an entire stage. Keep
            # unanswered prior fields in its replacement reserve.
            from .mobile import State
            from .survey_reserve import reserve
            prior=State(self.start.order,loop.ledger.facts,r.active(),0.,
                        r.execution_deadline_monotonic-monotonic(),
                        loop.model.request_budget.limit-loop.model.calls-1,3,r.motion_limit-r.flight.motion,
                        local_detail=local_grant(loop.options,r.intent))
            t=perf_counter()
            renewed=reserve(prior,loop.options,unanswered=tuple(self.lost),sent=True,committed=True)
            duration=perf_counter()-t
            self.plain=renewed
            r.log("sweep-reprice",step=loop.step+1,compute_s=duration,proof=renewed,changed=renewed["ok"])
            if not renewed["ok"]:
                self.notice(loop,"late-rebooking")


def queue_repairs(loop,items,*,whole=False):
    loop.whole_repair=whole
    r=loop.robot
    loop.front_repairs=list(items)
    loop.repair_grant=(r.intent,r.epoch,r.active())


def authorized_repairs(loop):
    """A valid exposure may outlive permission to schedule its use."""
    r=loop.robot
    if (loop.repair_grant==(r.intent,r.epoch,r.active()) and stable(loop,loop.ledger.offer,
            whole=getattr(loop,"whole_repair",False))
            and all(v[0]["key"] in loop.ledger.offer and v[0]["key"] not in loop.ledger.facts
                    for v in loop.front_repairs)):
        return True
    r.log("sweep-repair-revoked",step=loop.step,pending=[x.name for x in loop.ledger.outstanding],
          cancelled=[v[0]["key"] for v in loop.front_repairs])
    loop.front_repairs=[]
    loop.sweep_return=loop.packet_tail=loop.packet_repairs=loop.repair_grant=None
    # The held D, when still current, has only been context for an S.
    # A held S would be a repeated failed primary if used for a new read.
    if loop.held and (not r.fresh() or not loop.repair_at or r.active()!=loop.repair_at
            or loop.repair_at in loop.ledger.facts or not loop.ledger.permits(loop.repair_at)):
        loop.held=None
    return False


def release_front(loop):
    r=loop.robot
    backup=loop.front_repairs[0]
    obs=backup[0]
    k=obs["key"]
    if (not loop.held or not stable(loop,loop.ledger.offer,whole=getattr(loop,"whole_repair",False))
            or not loop.ledger.offer or k not in loop.ledger.offer or k in loop.ledger.facts or obs["epoch"]!=r.epoch
            or not r.fresh() or not matches(obs,r.flight.goals[k])
            or sha256(obs["data"]).hexdigest()!=obs["sha256"] or loop.releases
            or obs["ros_stamp"]<=obs["after"]):
        raise RuntimeError("Invalid supplemental camera source")
    loop.front_repairs.pop(0)
    here=loop.held
    loop.held=backup
    loop.archive()
    loop.held=here
    loop.repair_front=dict(station=k,image_id=loop.releases[-1]["image_id"],
                           field=loop.ledger.name(k) if getattr(loop.ledger,"schema",None) else "cracked")
    r.log("sweep-repair",step=loop.step+1,site=k,exposure=obs["exposure"],
          image_id=loop.repair_front["image_id"])
    items,loop.releases=loop.releases,[]
    return items
def hold_before_transfer(loop,state,decision,task,current):
    """Keep distinct spare exposures at a stationary paid repair or before flight."""
    r=loop.robot
    saved=[]
    condition=decision["proof"]
    if (not stable(loop,state.order) or condition["repair"]!=loop.protected or
            not loop.ledger.permits(state.at)):
        return None
    for _ in range(condition["repair"]):
        if (task.done() or not stable(loop,state.order) or r.active()!=state.at
                or state.facts!=loop.ledger.facts or not loop.ledger.permits(state.at)):
            break
        initial=saved[-1] if saved else current
        saved.append(spare(loop,initial))
    return saved
class VariableBooking(Booking):
    """A prefix of 1–3 fronts on each ordinary controller turn.

    Photographs become history only after an earlier reply is checked.
    The normal receiver owns semantic facts, ID release and the final report.
    """
    variable=True

    def __init__(self,loop,state,proof):
        self.start=state
        self.proof=proof
        self.groups=tuple(tuple(g) for g in proof["packets"])
        from .sweep import forward
        if (tuple(x for g in self.groups for x in g)!=forward(state) or
                (self.groups!=(forward(state),) or len(forward(state))!=4
                 if proof.get("whole") else not all(1<=len(g)<=3 for g in self.groups)) or not loop.held or
                proof["mode"]!="variable-fronts" or not proof["ok"]):
            raise ValueError("Mismatch between inspection scope and proposed groups")
        self.i=0
        self.staged=[loop.held]
        loop.held=None
        self.batch=[]
        self.backup={}
        self.lost=[]
        self.opened=0.
        self.cancelled=None
        self.plain=None
        self.queued=None

    def current(self,loop):
        return self.batch[-1]

    def bound(self,loop,pending,carried=None):
        from .frontier_batches import due
        r=loop.robot
        return due(self.proof,loop.options,self.i,remaining=r.execution_deadline_monotonic-monotonic(),
                   motion=r.motion_limit-r.flight.motion,slots=loop.model.request_budget.limit-loop.model.calls,
                   pending=pending,carried=carried,
                   secured=bool(self.staged and self.staged[-1][0]["key"] in self.backup))

    def prepare(self,loop):
        r=loop.robot
        group=self.groups[self.i]
        def stop(why):
            if self.staged and r.active()==self.staged[-1][0]["key"]:
                loop.held=self.staged.pop()
            self.abandon(loop,why)
        if (loop.held or loop.releases or not self.valid(loop)
                or tuple(f[0]["key"] for f in self.staged)!=group[:len(self.staged)]):
            stop("stage-changed")
            return
        start=perf_counter()
        check=self.bound(loop,False,len(self.staged))
        dt=perf_counter()-start
        r.log("sweep-renew",step=loop.step+1,packet=self.i,carried=len(self.staged),
              proof=check,compute_s=dt)
        if not check["ok"] or dt>loop.options["compute_ms"]/1000.:
            stop("unfunded-group")
            return
        while len(self.staged)<len(group):
            k=group[len(self.staged)]
            if k in loop.ledger.facts or not r.single_leg(k) or not self.valid(loop):
                stop("no-admission")
                return
            if self.staged:
                last=self.staged[-1][0]["key"]
                if last not in self.backup:
                    self.backup[last]=spare(loop,self.staged[-1])
            if (not self.bound(loop,False,len(self.staged))["ok"] or not self.valid(loop)
                    or not loop.ledger.permits(k) or not r.single_leg(k)):
                stop("post-shutter-limit")
                return
            r.move(k,single=True)
            self.staged.append(r.observe())
        if (not self.valid(loop) or r.active()!=group[-1] or not self.bound(loop,False)["ok"]
                or any(obs["key"]!=k or obs["epoch"]!=r.epoch for k,(obs,_) in zip(group,self.staged))):
            stop("unavailable-after-collection")
            return
        self.batch=[]
        for item in self.staged[:-1]:
            loop.held=item
            loop.archive()
            self.batch.append((dict(item[0],image_id=loop.releases[-1]["image_id"]),item[1]))
        loop.held=self.staged[-1]
        self.batch.append(loop.held)
        self.staged=[]
        if self.i:
            self.queued=dict(facts=loop.ledger.facts,intent=r.intent,calls=loop.model.calls)
        r.log("sweep-ready",step=loop.step+1,packet=self.i,group=group,
              source=self.batch[0][0].get("image_id"),exposures=[f[0]["exposure"] for f in self.batch])

    def release(self,loop):
        if (not self.valid(loop) or loop.ledger.facts!=self.queued["facts"]
                or self.queued["intent"]!=loop.robot.intent or self.queued["calls"]!=loop.model.calls
                or loop.held is not self.batch[-1] or len(loop.releases)!=len(self.batch)-1):
            raise RuntimeError("Changed batch between reply and observation")
        self.queued=None
        items,loop.releases=loop.releases,[]
        return items

    def inputs(self,loop,data,images):
        from .survey_pair import bundle_block,MANY_NOTICE
        from .mobile_execution import bound_pair_images
        group=self.groups[self.i]
        count=len(group)
        last=self.current(loop)[0]
        if (not self.valid(loop) or self.queued or not images or last["key"]!=data["geometry"]["station"]
                or sha256(images[-1]["data"]).hexdigest()!=last["sha256"]
                or loop.robot.active()!=group[-1]):
            raise ValueError("Wrong exposure at the active position")
        nxt=self.following()
        expected=group+(nxt[0] if nxt else None,)
        if count==1:
            return data,images,expected,loop.system
        photos=[s[0] for s in self.batch[:-1]]+[dict(last,image_id=data["current_image_id"])]
        first=dict(data,current_image_id=photos[0]["image_id"],geometry=self.batch[0][1],
                   view_history=data["view_history"][:1-count])
        packet=bundle_block(first,photos,data["geometry"],loop.ledger.offer,
                      [v.name for v in loop.ledger.outstanding],0.,data["view_history"][0],
                      full_width=bool(self.proof.get("whole")))
        if packet["view_history"]!=data["view_history"]:
            raise ValueError("One or more held observations changed")
        chosen=bound_pair_images(loop.robot,data,images,packet)
        offset=int(count<4)
        if (len(chosen)!=count+offset or any(sha256(v["data"]).hexdigest()!=m["sha256"]
                                      for v,m in zip(chosen[offset:],photos))):
            raise ValueError("Unverified survey attachment")
        loop.robot.log("paired-input",step=loop.step,fields=packet["pending_surveys"],
                       exposures=[m["exposure"] for m in photos])
        return packet,chosen,expected,loop.system+MANY_NOTICE

    def before_question(self,loop,shown):
        if (not self.valid(loop) or tuple(shown[:-1])!=self.groups[self.i] or self.staged
                or not self.bound(loop,False)["ok"] or loop.robot.active()!=shown[-2]):
            self.notice(loop,"changed-before-question")
            return False
        if self.proof["tail"].get("conditional_pair"):
            loop.ids.track_front(self.groups[self.i],loop.robot.intent)
        self.opened=monotonic()
        return True
