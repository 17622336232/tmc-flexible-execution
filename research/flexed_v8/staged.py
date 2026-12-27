"""A capacity-limited continuation of a verified GPT task (V8 IV).

Execution owns the live receiver and actuator. This module only describes
the finite packet boundaries and a checked amendment after the first reply.
There is no command or evidence in a probability estimate.
"""
from dataclasses import dataclass,fields,replace
from time import perf_counter

from .capacity_cost import Job,Edit,choices
from .conditional_choice import reserve
from .dual_sensor import opposite
from .observed_work import ObservedPlan


@dataclass(frozen=True)
class Staged(ObservedPlan):
    cut: int=0
    width: int=0
    ahead: tuple=()
    bundle: tuple=()

    def __post_init__(self):
        super().__post_init__()
        if (not self.gated or self.named or not self.finish or self.priority or self.immediate_follow
                or self.batch or self.combine_follow or self.split_at or self.excluded or not self.delay
                or not self.advance or not self.width_implicit or not self.follow_implicit
                or not 2<=self.width<=4 or not self.width<len(self.order)<=2*self.width
                or not 1<=self.cut<len(self.order) or max(self.cut,len(self.order)-self.cut)>self.width
                or len(self.order)!=len(self.follow) or len(self.order)!=len(set(self.order))
                or not all(k.startswith("S") for k in self.order)
                or set(self.follow)!={opposite(k) for k in self.order}
                or self.bundle and self.ahead):
            raise ValueError("Incomplete or unauthorized camera partition")
        for g in (self.ahead,self.bundle):
            if len(g)>self.width or len(g)!=len(set(g)):
                raise ValueError("Duplicate or over-capacity amendment")
        if self.bundle and (not set(self.tail)<=set(self.bundle) or
                not set(self.bundle)-set(self.tail)<={opposite(k) for k in self.head}):
            raise ValueError("A secondary cannot grant its own observation")
        if self.ahead and not set(self.ahead)<={opposite(k) for k in self.head}:
            raise ValueError("A required detail was not issued by the first observation")
        if self.collective and (self.ahead or self.bundle):
            raise ValueError("Unresolved aggregate")

    @property
    def head(self):
        return self.order[:self.cut]

    @property
    def tail(self):
        return self.order[self.cut:]

    def next(self,facts,delayed=False):
        if any(key not in facts for key in self.head):
            if any(key in facts for key in self.order):
                raise ValueError("Partial first receipt requires handback")
            return self.head
        if any(key not in facts for key in self.tail):
            if any(key in facts for key in self.tail):
                raise ValueError("Partial next receipt requires handback")
            if self.ahead and not set(self.ahead)<=set(facts):
                ask=self.ahead
            else:
                ask=self.bundle or self.tail
            if any(k in facts or k in self.follow and facts.get(opposite(k)) is not True for k in ask):
                raise ValueError("Unconfirmed secondary in the next packet")
            return ask
        due=tuple(k for k in self.follow if k not in facts and facts.get(opposite(k)) is True)
        return due[:self.width]


def commission(robot,plan,reply,authority):
    """Do not enlarge a plan's scope, discard a preference or infer a delegation."""
    if (not plan or not authority or not robot.timing_scope or
            not getattr(robot.flight,"controlled_camera",False) or not authority.synthetic or
            robot.timing_scope!=robot.original_measurement_scope or robot.ledger.rows
            or not robot.timing_scope.independent_follow or not robot.timing_scope.combine
            or not robot.timing_scope.parallel or not robot.timing_scope.defer
            or not plan.follow_implicit or not plan.width_implicit or plan.named
            or not plan.finish or not plan.gated or "on_follow" in reply.get("work",{})
            or authority.width!=getattr(robot.inspection,"max_surveys",None)
            or set(plan.order)!=set(robot.ledger.sites) or plan.epoch!=robot.epoch
            or tuple(plan.order)!=authority.sites
            or authority.scope!=robot.timing_scope):
        return None
    attributes={k.name:getattr(plan,k.name) for k in fields(plan)}
    attributes["follow"]=tuple(opposite(k) for k in reversed(plan.order))
    return Staged(**attributes,cut=authority.cut,width=authority.width)


def routes(plan,facts):
    return {plan.route(facts,w,True) for w in plan.active_bits(facts)}


def observed(plan,book,robot):
    """No condition-unknown secondary is part of a mixed packet."""
    job=Job(plan.order,plan.cut,plan.width,bool(getattr(book.schema,"precollect",False)),plan.collective)
    facts=book.facts
    if (set(facts)!=set(job.head) or robot.active() not in (job.tail[0],job.head[-1])
            or not robot.timing_scope or not robot.timing_scope.combine or not robot.fresh()):
        return ()
    allowed=choices(job,facts,robot.active(),())
    return tuple(a for a in allowed if not a.target and all(book.permits(k) for k in a.early))


def apply(plan,edit,known,here,held):
    if edit.kind=="W":
        return plan
    if (set(known)!=set(plan.head) or not edit.early or
            any(known.get(opposite(k)) is not True for k in edit.early)):
        raise ValueError("Cannot bundle hypothetical work")
    if edit.kind=="separate":
        return replace(plan,ahead=edit.early)
    if edit.kind!="combine":
        raise ValueError("Undeclared arrangement")
    tail=plan.tail
    group=((tail[0],)+edit.early+tail[1:] if here==tail[0] and held else edit.early+tail)
    return replace(plan,bundle=group)


def after_first(work,task):
    """Recompute and recheck one program, including the approach from the actual pose."""
    r,p,book=work.robot,work.plan,work.book
    if (not isinstance(p,Staged) or work.group!=p.head or not work.valid() or not task
            or not r.timing_scope.applies(task,r) or not r.staged):
        return
    start=perf_counter()
    frame=work.frame()
    state=book.facts
    opt=work.loop.options
    until=start+opt["compute_ms"]*.001
    variants=observed(p,book,r)
    if not variants:
        return
    if bool(work.loop.held) and work.loop.held[0]["key"]!=frame.at:
        raise ValueError("Lost physical source")
    from .stage_pricing import pack
    edit,summary=pack(r.staged,variants,state,frame.at,bool(work.loop.held),until,plan=p)
    reason="preserve"
    proof={}
    if edit.kind!="W":
        renewed=apply(p,edit,state,frame.at,bool(work.loop.held))
        proof=reserve(routes(renewed,state),frame,r.flight.goals,opt,approach_first=True,until=until)
        now=work.frame()
        if (proof["ok"] and work.valid() and state==book.facts and frame.at==now.at
                and proof["sends"]<=now.sends and proof["motion"]<=now.motion
                and proof["seconds"]<=now.seconds and perf_counter()<until
                and r.staged.scope==r.timing_scope and all(book.permits(k) for k in edit.early)):
            work.plan=renewed
            reason="verified"
        else:
            reason="calculation-limit" if perf_counter()>=until else "joint-limit"
    r.log("selection",step=work.loop.step,stage="first-receipt",why=reason,
          selected=edit.label if reason=="verified" else "W",visible=tuple(sorted(state.items())),
          available=[v.label for v in variants],estimate=summary,proof=proof,compute_s=perf_counter()-start)
