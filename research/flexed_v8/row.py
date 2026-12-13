"""Detect a finite co-read inside an open equipment inspection.

The model's visible regions can be used to offer a shared *reading* after
its actual grounding reply. This never certifies a row boundary, the true
number of devices, a body identifier, a crack outcome or a return path.
The interface accepts no future requests or scoring data.
"""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Region:
    box: tuple
    description: str

@dataclass(frozen=True)
class SharedRead:
    source: str
    frame: str
    question: str
    available: float
    regions: tuple
    total_proposed: int
    rejected: int
    reason: str

    def actionable(self):
        return self.reason=="partial-local-candidate" and len(self.regions)>1

    def matches(self,clock,params,digests):
        if (not self.actionable() or clock<self.available or digests!=[self.source]
                or params.get("question")!=self.question or params.get("frame_id")!=self.frame):
            return None
        box=params.get("bbox_in_attached_photo")
        if not isinstance(box,(list,tuple)):
            return None
        query=Region(tuple(box),params.get("target_description"))
        return self.regions.index(query) if query in self.regions else None


def bounded_region(value):
    if not isinstance(value,dict) or value.get("view_sufficient") is not True:
        return None
    box=value.get("bbox")
    text=value.get("description")
    if (not isinstance(box,(tuple,list)) or len(box)!=4 or not isinstance(text,str) or not text.strip()
            or any(type(i) not in (int,float) or not isfinite(i) for i in box)
            or not (0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1)):
        return None
    return Region(tuple(box),text)


def candidate(task,prior,detector,source):
    """Apply a conservative check to the project's archived structured replies.

    The scope is deliberately narrow: a common unrestricted crack check for
    all observed devices. A gated identity/temperature is not part of it.
    """
    def stop(why):
        return SharedRead("","","",0.,(),0,0,why)
    required=("input","output","return_monotonic_seconds","dispatched_monotonic_seconds")
    if any(not isinstance(x,dict) or x.get("error") or any(k not in x for k in required)
           or not isinstance(x.get("output"),dict) for x in (prior,detector)):
        return stop("missing-receipt")
    if not (prior["dispatched_monotonic_seconds"]<=prior["return_monotonic_seconds"]<=
              detector["dispatched_monotonic_seconds"]<=detector["return_monotonic_seconds"]):
        return stop("unavailable-plan")
    scope=prior["output"].get("program") or {}
    condition=prior["output"].get("conditional") or {}
    query=detector["input"]
    if (not isinstance(scope,dict) or not isinstance(scope.get("scope"),dict) or
            not isinstance(scope.get("fields"),dict) or not isinstance(condition,dict) or
            not isinstance(query,dict) or not isinstance(query.get("question"),str)
            or not query.get("object_scope")):
        return stop("outside-scope")
    question=query.get("question") or ""
    if (not isinstance(task,str) or "裂纹" not in task or prior["input"].get("authorized_task")!=task
            or (scope.get("scope") or {}).get("mode")!="all"
            or (scope.get("fields") or {}).get("cracked")!="flag"
            or condition.get("status")!="supported"
            or "裂纹" not in question or condition.get("question")!=question
            or condition.get("object_scope")!=query.get("object_scope")
            or any(s in question for s in ("编号","温度","温标","身份"))):
        return stop("outside-scope")
    if (not source or source.get("verified") is not True or not source.get("frame")
            or source.get("frame")!=query.get("onboard_image_id")
            or not source.get("digest") or detector.get("image_sha256")!=[source["digest"]]
            or source.get("available",float("inf"))>detector["dispatched_monotonic_seconds"]):
        return stop("unverified-frame")
    raw=detector["output"].get("targets")
    if not isinstance(raw,list) or len(raw)>16:
        return stop("invalid-scope")
    regions=[bounded_region(x) for x in raw]
    # Reject both copies of an ambiguous region. Never merge identities on
    # the basis of a similar name or the model's claims about row completeness.
    keep=tuple(r for r in regions if r and sum(1 for x in regions if x and x.box==r.box)==1)
    reason="partial-local-candidate" if len(keep)>1 else "fewer-than-two-bound-regions"
    return SharedRead(source["digest"],source["frame"],question,detector["return_monotonic_seconds"],
                      keep,len(raw),len(raw)-len(keep),reason)
