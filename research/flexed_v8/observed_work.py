"""Condition the unfinished job on receipts the robot actually has (V8 IV).

A continuation certificate may rule out an *impossible* suffix but never
release a measurement. A complementary rejection can remove work only on
a new delegation, before its next operation is compared with the ordinary
controller's move. Evidence, reports and grants remain in the original ledger.
"""
from dataclasses import dataclass,fields,replace

from .collective import possibilities
from .dual_sensor import PairLedger,opposite
from .material_execution import MaterialWork
from .paired_choice import Plan
from .filter_proof import Proof


@dataclass(frozen=True)
class ObservedPlan(Plan):
    extrema: str=""
    counts: tuple=()
    excluded: tuple=()
    contract: object=None

    def active_bits(self,facts):
        # A different fact snapshot must not inherit a smaller support.
        sites=set(self.order)
        visible=sites.intersection(facts)
        if (self.extrema and self.collective and visible and visible!=sites
                and visible=={q[0] for q in self.counts}
                and all(facts[k] is False for k in visible)):
            measured={k:v for k,v,token in self.counts}
            for released in possibilities(self.order,measured,self.extrema):
                yield {k:k in released for k in self.order}
            return
        yield from super().active_bits(facts)


def measured(book,sites):
    evidence=[]
    for k in sites:
        if k not in book.rows:
            continue
        value=book.measurements.get(k)
        token=book.rows[k].get("evidence_image_id")
        if (type(value) is not int or value<0 or type(token) is not str or not token
                or any(pic==token for _,_,pic in evidence)):
            raise ValueError("A count lacks a distinct accepted exposure")
        evidence.append((k,value,token))
    return tuple(evidence)


def disqualified(book,site,contract):
    """Check the real value and proposal against an independent task proof."""
    source=opposite(site)
    if (not isinstance(contract,Proof) or source not in book.rows or site in book.rows or not isinstance(book,PairLedger)
            or book.schema.single_target or book.conflict or book.violations):
        return None
    raw=book.rows[source]
    parsed=book.schema.fields(raw,book.sites)
    if not parsed or len(parsed)!=1 or parsed[0][0]!=source:
        return None
    reading=parsed[0][1]
    token=raw.get("evidence_image_id")
    if (reading.get("possible") is not False or book.facts.get(source) is not False
            or type(token) is not str or not token or any(
            other!=source and r.get("evidence_image_id")==token for other,r in book.rows.items())
            or site in {v.name for v in book.outstanding}):
        return None
    observations=[(k,v) for k,v in reading.items() if k in book.schema.properties]
    if len(observations)!=1:
        return None
    k,v=observations[0]
    if (type(v) is not bool or not contract.agrees(book.schema,source,reading)
            or (k,not v) not in contract.tests):
        return None
    return (site,source,k,v,token)


def condition(plan,book,contract=None):
    """A fresh delegation only. Return None to leave control with GPT."""
    if (book.conflict or book.violations or book.epoch!=plan.epoch or not plan.finish
            or set(plan.follow)!={opposite(k) for k in plan.order}):
        return None
    attrs={f.name:getattr(plan,f.name) for f in fields(Plan)}
    if plan.collective and book.collective and book.schema.op in ("all_max","all_min"):
        try:
            seen=measured(book,plan.order)
        except ValueError:
            return None
        return ObservedPlan(**attrs,extrema=book.schema.op,counts=seen)
    if (plan.named or plan.gated or plan.collective or not isinstance(book,PairLedger)
            or not book.schema.pair_sources or book.schema.single_target or plan.split_at
            or plan.priority or plan.immediate_follow):
        return plan
    filters=dict(plan.filters)
    if not isinstance(contract,Proof):
        return plan if not book.rows else None
    if (set(filters)!=set(book.schema.properties) or len(filters)!=len(plan.filters)
            or any(type(v) is not bool for v in filters.values())):
        return plan if not book.rows and not filters else None
    if (tuple(sorted(filters.items()))!=contract.tests or
            any(not contract.agrees(book.schema,k,v) for k,v in book.measurements.items())):
        return None
    withheld=[]
    for k in plan.order:
        reason=disqualified(book,k,contract)
        if reason:
            withheld.append(reason)
    if not withheld:
        return plan
    dropped={q[0] for q in withheld}
    attrs.update(order=tuple(k for k in plan.order if k not in dropped),
                 follow=tuple(k for k in plan.follow if opposite(k) not in dropped))
    if not attrs["order"]:
        return None
    remaining={v.name for v in book.outstanding}
    if not remaining<=set(attrs["order"]+attrs["follow"]):
        return None
    return ObservedPlan(**attrs,excluded=tuple(withheld),contract=contract)


def refreshed(plan,book):
    """A replacement or revocation invalidates a previous proof immediately."""
    if not isinstance(plan,ObservedPlan):
        return plan
    if book.conflict or book.violations or book.epoch!=plan.epoch:
        return None
    if plan.excluded:
        if (not isinstance(plan.contract,Proof) or tuple(sorted(plan.filters))!=plan.contract.tests
                or any(disqualified(book,q[0],plan.contract)!=q for q in plan.excluded)):
            return None
    if not plan.extrema:
        return plan
    if not book.collective or book.schema.op!=plan.extrema:
        return None
    try:
        current=measured(book,plan.order)
    except ValueError:
        return None
    if not set(plan.counts)<=set(current):
        return None
    return plan if current==plan.counts else replace(plan,counts=current)


class ObservedWork(MaterialWork):
    """Retain normal execution and the same receipt and permission checks."""
    def quote(self,known,frame,signal,stored=()):
        choice,expires=super().quote(known,frame,signal,stored)
        if self.loop.options.get("exact_optional") and not stored:
            from .single_pressure import check
            choice=check(self,choice,known,frame,signal)
        return choice,expires

    def ordinary(self,model,data,images,execute,trace):
        result=super().ordinary(model,data,images,execute,trace)
        if self.loop.options.get("connection_history"):
            from .connection import remember
            remember(self,model,data)
        if self.plan:
            self.bound_task=data.get("authorized_task")
            self.bound_scope=self.robot.timing_scope
            if getattr(self.robot,"staged",None):
                from time import perf_counter
                from .staged import commission
                start=perf_counter()
                staged=commission(self.robot,self.plan,result[0],self.robot.staged)
                if staged is None or not self.bound_scope.applies(self.bound_task,self.robot):
                    self.stop("unconfirmed-capacity-contract")
                else:
                    self.plan=staged
                    self.priced=self.delayed=True
                    self.robot.log("selection",step=self.loop.step,stage="capacity",
                           selected=staged.cut,cap=staged.width,compute_s=perf_counter()-start)
        return result

    def valid(self):
        if (not super().valid() or not self.bound_scope or self.bound_scope!=self.robot.timing_scope
                or not self.bound_scope.applies(self.bound_task,self.robot)):
            return False
        if getattr(self.plan,"excluded",()) and (
                self.plan.contract.owner!=self.bound_scope.instruction_hash or
                getattr(self.book,"filter_proof",None)!=self.plan.contract):
            return False
        updated=refreshed(self.plan,self.book)
        if updated is None:
            return False
        self.plan=updated
        return True

    def check(self,frame,step):
        if not self.valid():
            return False
        return super().check(frame,step)

    def release(self):
        if self.loop.options.get("mixed_observations"):
            from .mixed_work import at_receipt
            if (not self.priced and not self.book.facts and self.plan
                    and isinstance(self.book,PairLedger) and self.loop.options.get("initial_pair")):
                # Let the ordinary first-batch quote run exactly once. In
                # the singleton case no camera, move or dispatch has taken
                # place. Recheck before changing its outstanding group.
                views=super().release()
                if (views or not self.plan or len(self.group)!=1 or self.prior or not self.priced
                        or self.loop.releases or self.robot.active()!=self.group[0]):
                    return views
                incumbent=self.plan
                at_receipt(self)
                return views if self.plan==incumbent else super().release()
            at_receipt(self)
        return super().release()

    def reprice_released(self,early,task):
        self.second_receipt=None
        if getattr(self.robot,"staged",None):
            from .staged import after_first
            return after_first(self,task)
        if (self.saved and self.loop.options.get("keep_single") and self.plan
                and not self.plan.batch and self.group and len(self.group)==1):
            from .second_visit import ordered_handoff
            if ordered_handoff(self,early,task):
                return
        if (not self.saved or not self.loop.options.get("second_visit") or not self.plan
                or not self.plan.batch or self.group!=self.plan.order):
            return super().reprice_released(early,task)
        from .second_visit import handoff
        handoff(self,early,task)

    def on_receipt(self,origin,early,destination):
        """An on-site-only instrument cannot read a retained view remotely.

        A photograph made at the current site can still be used there.
        Only release custody after the ordinary controller has committed
        to a different visit and retained the early exposure for later.
        """
        action=super().on_receipt(origin,early,destination)
        if (self.loop.options.get("onsite_only") and action=="direct" and self.saved
                and self.saved[0].site==early and destination!=early):
            self.discard("onsite-required-after-intervening-visit")
        return action

    def settle(self,early,destination):
        if getattr(self,"second_receipt",None):
            old,at,first,token=self.second_receipt
            self.second_receipt=None
            if self.saved:
                source,item=self.saved
                if (at==early==self.robot.active() and destination==first
                        and self.valid() and source.token==token and source.site==old
                        and self.book.permits(first) and self.robot.may_capture(first)
                        and source.check(self.robot,item,for_read=True)):
                    if early!=destination:
                        self.loop.held=None
                    return early
                self.discard("changed-between-grant-and-consumption")
        return super().settle(early,destination)
