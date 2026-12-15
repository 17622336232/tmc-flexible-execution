"""Share the return flight with a single paid re-read, never with its release.

This is an alternate witness for an ordinary one-field survey. A group
of fronts, a changed order or a replacement order has its own contract.
No release, exposure, re-read, direction or final instruction is dropped.
"""
from dataclasses import replace
from hashlib import sha256
from math import isfinite
from time import perf_counter

from .proof import Load


def costs(opt):
    m,p,a,c=(opt[key+"_bound"] for key in ("move","photo","service","check"))
    if any(not isfinite(v) or v<=0 for v in (m,p,a,c)):
        raise ValueError("Invalid return bounds")
    # Adjacent S: return one leg, fresh photo, read and rejoin one leg.
    survey=2*(m+c)+2*p+a+2*c
    # Adjacent D: even an explicit observe may require two legs back
    # and a brand new photo. Only the last two legs and next shutter
    # share the *second* read. Both deposits of motion remain charged.
    detail=2*(m+c)+p+c+max(a,2*(m+c)+p)+c
    return survey,detail,4*m


def reserve(s,head,opt):
    path=s.order
    if (s.retry_window is not True or type(s.retry_spent) is not bool or not opt.get("recover_while_reading") or
            not opt.get("reserve_terminal_order") or not opt.get("inbound_recourse")
            or not opt.get("strict_sweep_receipt") or not opt.get("reconsider_owed")
            or not 3<=len(path)<=6 or path!=tuple("S%d"%(i+1) for i in range(len(path)))
            or not s.shutter or len(head)<2 or head!=path[-len(head):] or s.at!=head[0]
            or head!=tuple(k for k in path if k not in s.facts)
            or not 0<=s.age<opt["service_bound"] or
            any(type(s.facts[k]) is not bool for k in path[:-len(head)])):
        return None
    released={"D"+k[1:] for k in path if s.facts.get(k) is True}
    if any(k not in released or not isinstance(v,str) or not v.strip()
           for k,v in s.facts.items() if k not in path):
        return None
    survey,detail,motion=costs(opt)
    if s.retry_spent:
        # A confirmed omission has consumed the shared allowance. This
        # continuation is only available to the same active reservation.
        return Load(0.,0.,0,exit=head[-1])
    return Load(max(survey,detail),motion,1,exit=head[-1])


def aligned_stops(flight):
    """Limit the short ordinary witness to well-localized measured S stops.

    Stops at equal index distance from a target differ in range by at
    most 0.10 m. Even after 0.35 m of tracking error, traversing both
    cannot achieve the 0.5 m improvement required by first_observed.
    """
    from .mobile import distance
    return all(k in flight.goals and k.startswith("S") and distance(v,flight.goals[k])<=.05
               for k,v in getattr(flight,"visited",{}).items())


def permitted(loop,grant):
    if not loop.options.get("recover_while_reading"):
        return False
    r=loop.robot
    return bool(loop.method not in ("original","common","without-early","without-transit")
                and grant.on_owed and grant.on_order and grant.order and r.intent==grant
                and r.scene["catalog"]["scene_conditions"].get("dynamic") is False
                and r.fresh() and aligned_stops(r.flight)
                and loop.ledger.offer==grant.order and not loop.ledger.conflict
                and not loop.ledger.violations and not loop.protected and not loop.sweep_return
                and not loop.sweep and not loop.pair and not loop.front_repairs
                and not loop.ids.active and not loop.ids.debt and not loop.ask_held
                and not loop.repair_front and not loop.retained and not loop.packet_tail)


class ReturnWindow:
    """A paid suffix that follows only executed moves and accepted facts."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.order=()
        self.epoch=None
        self.unused=False
        self.retry=None

    def valid(self,loop,grant):
        return bool(self.order and self.order==grant.order and self.epoch==loop.robot.epoch
                    and permitted(loop,grant))

    def spent(self,loop,prior):
        return self.valid(loop,prior) and not self.unused and not loop.recovery_due

    def handoff(self,loop,prior,reply,early,transit):
        """Honor a changed explicit goal at the *actual* intervening pose.

        The original action executor rechecks permission and reachability.
        It must run instead of an obsolete automatic restoration. A deferred
        observation at the abandoned site retains its outstanding status.
        """
        if (not self.order or not (early or isinstance(transit,tuple) and len(transit)==3)
                or loop.sweep or loop.pair or loop.ids.active or loop.ask_held
                or not isinstance(reply,dict) or reply.get("report")):
            return False
        r=loop.robot
        action=reply.get("action")
        if (not isinstance(action,dict) or action.get("type")!="move"
                or not (action.get("immediate") is True or prior.on_order and not r.intent.on_order
                        or prior.on_owed and not r.intent.on_owed)
                or loop.ledger.violations or loop.ledger.conflict or not r.fresh()):
            return False
        dest=r.resolve(action.get("goal"))
        if not dest or dest=="H" or not loop.ledger.permits(dest):
            return False
        if loop.held and dest!=r.active():
            loop.archive()
        self.clear()
        loop.recovery_due=None
        r.log("read-return-superseded",step=loop.step,origin=r.active(),site=dest)
        return True

    def receipt(self,loop,grant,before,at,early,data,reply):
        if not loop.options.get("recover_while_reading"):
            return
        activated=early and early.get("proof",{}).get("retry_during_read")
        if not (self.order or activated):
            return
        r=loop.robot
        a=reply.get("action") if isinstance(reply,dict) else None
        if (not isinstance(a,dict) or a.get("immediate") is True or reply.get("report")
                or not permitted(loop,r.intent) or r.intent.order!=grant.order
                or (self.order and not self.valid(loop,r.intent))
                or any(data.get(k) for k in ("pending_details","pending_surveys","pending_recheck"))):
            r.log("read-return-ended",step=loop.step,site=at)
            self.clear()
            return
        if activated and not self.order:
            self.order=grant.order
            self.epoch=r.epoch
            self.unused=True
            r.log("read-return-paid",step=loop.step,site=at,legs=4)
        self.retry=None
        if (at=="H" or at in before or at in loop.ledger.facts or
                not (at in self.order or at.startswith("D") and before.get("S"+at[1:]) is True)):
            return
        # A real omission at S or D consumes the same sole allowance.
        # A command-only turn over a previously paid field does not.
        if not self.unused:
            self.clear()
            r.log("read-return-ended",step=loop.step,site=at,reason="repeated-miss")
            return
        self.unused=False
        r.log("read-return-consumed",step=loop.step,site=at)
        if at in self.order:
            # The single-front proof paid for immediate restoration at
            # the adjacent bay. Leaving the debt until the far end of
            # the row can require more than the reserved flight budget.
            here=r.active()
            goal=r.resolve(a.get("goal")) if a.get("type")=="move" else None
            i=self.order.index(at)
            nxt=self.order[i+1] if i+1<len(self.order) else None
            if ((here==at or early and here==nxt and early.get("target")==here)
                    and (a.get("type") in ("observe","record") or
                         a.get("type")=="move" and goal in (at,nxt) and goal)
                    and loop.ledger.permits(at)):
                loop.recovery_due=at
                if here!=at:
                    loop.archive()
                    # A stored S waypoint may precede the nominal pose.
                    # If unavailable directly, use the D-style two-way
                    # budget and reserve overlap on the fresh S response.
                    extra=not r.single_leg(at)
                    r.move(at)
                    if extra:
                        self.retry=(loop.step,at,data["current_image_id"],r.intent,r.return_boundary[1])
                if r.active()!=at or not r.fresh():
                    raise RuntimeError("New S exposure requires the original pose")
                r.log("read-return-restore",step=loop.step,site=at,origin=here)
                return dict(ok=False,note="正面判读仍未收到，已留在或回到该位置重新拍摄。",
                            **r.snapshot())
            self.clear()
        if (at.startswith("D") and a.get("type") in ("record","observe","move")
                and loop.ledger.permits(at)):
            self.retry=(loop.step,at,data["current_image_id"],r.intent,r.return_boundary[1])
            # The first answer may arrive before departure. A non-urgent
            # request for the next already released D is still covered by
            # on_order. Reacquire here instead of leaving the old debt for
            # a longer, unpriced route. An explicit priority wins above.
            if not early and r.active()==at:
                goal=r.resolve(a.get("goal")) if a.get("type")=="move" else None
                debt=[k.name for k in loop.ledger.outstanding]
                if (a.get("type") in ("observe","record") or
                        goal and goal in debt and goal.startswith("D") and loop.ledger.permits(goal)):
                    loop.recovery_due=at
                    r.log("read-return-stay",step=loop.step,site=at)
                    return dict(ok=False,note="编号仍未核实，先在当前工位另拍一张补读。",**r.snapshot())

    def fresh_retry(self,loop,prior,data,images):
        """Only the immediately following, actually re-exposed view."""
        if not self.retry or not self.valid(loop,prior):
            return False
        step,at,source,grant,boundary=self.retry
        here=data.get("current_image_id")
        if (loop.recovery_due!=at or loop.step!=step+1 or grant!=prior or at!=loop.robot.active()
                or at in loop.ledger.facts or not loop.ledger.permits(at) or not images
                or data.get("geometry",{}).get("station")!=at or source==here
                or not all(isinstance(k,str) and k.startswith("onboard_") and k[8:].isalnum()
                           for k in (source,here))):
            return False
        from .referee import read
        from .arrival import matches
        old,new=[read(loop.root/(k+".json")) for k in (source,here)]
        # The two requested IDs must each match the original immutable
        # camera receipt, including the pose and timestamp after arrival.
        def original(meta,name):
            frame=loop.robot.flight.frames.get(meta.get("exposure"))
            keys=("key","epoch","camera_begin","received","ros_stamp","after","position","yaw","sha256")
            if (not frame or meta.get("image_id")!=name or
                    any(k not in meta or meta[k]!=frame.get(k) for k in keys)
                    or not isinstance(meta["position"],dict) or
                    any(k not in meta["position"] for k in "xyz")):
                return False
            return (meta["ros_stamp"]>meta["after"] and meta["camera_begin"]<=meta["received"]
                    and sha256((loop.root/(name+".jpg")).read_bytes()).hexdigest()==meta["sha256"]
                    and matches(meta,loop.robot.flight.goals[at]))
        if not original(old,source) or not original(new,here):
            return False
        return bool(old["key"]==new["key"]==at
                    and old["exposure"]!=new["exposure"] and old["epoch"]==new["epoch"]==self.epoch
                    and old["received"]<=boundary<=new["camera_begin"]<=new["received"]
                    and new["ros_stamp"]>max(old["ros_stamp"],new["after"])
                    and new["sha256"]==sha256(images[-1]["data"]).hexdigest())

    def rejoin_survey(self,loop,state):
        from .inbound import capacity
        t0=perf_counter()
        i=self.order.index(state.at)
        if i+1>=len(self.order) or self.unused or state.order!=self.order:
            return None
        target=self.order[i+1]
        if target in state.facts or not loop.robot.single_leg(target):
            return None
        # The ordinary fee is already consumed. Pay a fresh, complete
        # bound after the real restoration. A new grant is never inferred.
        proof=capacity(replace(state,retry_spent=True,age=0.),target,loop.options)
        runtime=perf_counter()-t0
        if not proof["ok"] or runtime>loop.options["compute_ms"]/1000:
            return None
        return dict(at=state.at,age=state.age,pending=state.work(),target=target,
                    selected="defer",why="rejoin-on-front",compute_s=runtime,
                    proof=dict(proof,repair=0,rejoining=True))

    def urgent(self,loop,state,prior,repair):
        """Use the existing overlap routine only if a serial continuation is tight.

        Once a repaired photo is in flight, there is no future retry credit.
        Otherwise the separate four-leg reserve stays locked to this suffix.
        """
        if repair and self.valid(loop,prior) and state.at in self.order:
            return self.rejoin_survey(loop,state)
        if (not self.valid(loop,prior) or not state.at.startswith("D")
                or any(type(state.facts.get(k)) is not bool for k in self.order)
                or state.order!=self.order or not state.work() or state.work()[0]!=state.at
                or (loop.recovery_due and not repair)):
            return None
        started=perf_counter()
        from .sweep import return_option
        _,seconds,motion=costs(loop.options)
        locked=self.unused
        if not locked:
            seconds=motion=0.
        pending=replace(state,remaining=state.remaining-seconds,
                        motion_left=state.motion_left-motion,sends=state.sends-int(locked))
        choice=return_option(pending,loop.options,0)
        if not choice:
            return None
        proof=choice["proof"]
        proof.update(seconds=proof["seconds"]+seconds,motion=proof["motion"]+motion,
                     sends=proof["sends"]+int(locked),retry_legs=4,
                     rejoining=bool(repair),reserved_retry=locked)
        choice.update(why="rejoin-on-read" if repair else "paid-return-overlap",
                      compute_s=perf_counter()-started)
        if choice["compute_s"]>loop.options["compute_ms"]/1000:
            choice.update(selected="wait",why="calculation-limit")
        return choice
