"""Certified two-step budget for a bounded event simulator only.

No transport, native flight adapter or online configuration exports this
capability. A duration estimate, or a map admission alone, never enables it.
"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class EventBounds:
    leg: float
    capture: float
    service: float
    # Disabling the second feature is for a cost decomposition.
    overlap: bool=True

    def matches(self,opt):
        return (all(type(v) in (int,float) and isfinite(v) and v>0 for v in
                     (self.leg,self.capture,self.service)) and type(self.overlap) is bool
                 and opt.get("move_bound")==self.leg and opt.get("photo_bound")==self.capture
                 and opt.get("service_bound")==self.service and opt.get("guarded_departure")
                 and opt.get("require_write") and opt.get("cover_custody_loss")
                 and not any(opt.get(k) for k in ("disable_second_leg","disable_material",
                     "disable_forward","position_method","split_survey","movement_only")))


@dataclass(frozen=True)
class PendingSlot:
    bounds: EventBounds
    issued: float
    written: float
    now: float

    @property
    def deadline(self):
        return self.issued+self.bounds.service

    def valid(self,opt):
        return (type(self.bounds) is EventBounds and self.bounds.matches(opt) and
                all(type(t) in (float,int) and isfinite(t) for t in (self.issued,self.written,self.now))
                and 0.<=self.issued<=self.written<=self.now<self.deadline)

    def eligible(self,opt,program,frame,stored,historical):
        return (not stored and not historical and frame.pending and self.valid(opt)
                and program.mode=="P+G" and len(program.visits)==2 and not program.follow and
                frame.at.startswith("S") and program.visits[0]=="D"+frame.at[1:] and
                program.visits[1].startswith("S") and program.visits[1]!=frame.at)


def live_slot(flight,signal,opt,now):
    bounded=getattr(flight,"event_bounds",None)
    if type(bounded) is not EventBounds:
        return None
    slot=PendingSlot(bounded,getattr(signal,"sent_at",None),getattr(signal,"written_at",None),now)
    return slot if slot.valid(opt) else None
