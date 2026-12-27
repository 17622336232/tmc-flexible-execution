"""Check past service-role comparability, without changing any original receiver.

No layout, method, reference answers or future service clocks are needed by
the actual selector. Store *evidence of eligibility*, not a cleaned log.
"""
from dataclasses import dataclass
from math import isfinite
from .repaired_reference import canonical


@dataclass(frozen=True)
class Context:
    valid: int
    size: int
    reason: str
    slots: tuple
    details: int
    stored: int

    @property
    def exact(self):
        return self.valid==self.size and self.reason=="matched"


def trace(jobs,receipts,indices,order,*,width,signature):
    """Longest comparable request prefix. A bad answer is never erased.

    Each check of the current input uses *earlier* issued and accepted
    records only. A mismatched output can only affect a later input.
    """
    if (not indices or width not in (1,len(order)) or len(set(order))!=len(order)
            or len(indices)*width>len(order) or any(i<=1 or i>len(jobs) for i in indices)
            or list(indices)!=sorted(set(indices))):
        raise ValueError("Invalid historical service sequence")
    expected=[]
    prior=None
    valid=0
    reason="matched"
    details=stored=0
    for number,j in enumerate(indices):
        request=jobs[j-1]
        data=request["input"]
        questions=data.get("question_photos",())
        keys=tuple(q["view"] for q in questions)
        ids=tuple(q["image_id"] for q in questions)
        images=request["image_sha256"]
        actual=data.get("records") or []
        extras=sum(isinstance(r,dict) and str(r.get("object_id","")).startswith("D")
                   for r in actual)
        details+=int(extras>0)
        current=bool(ids) and data.get("current_image_id")==ids[-1]
        stored+=int(not current)
        if reason!="matched":
            continue
        if (len(keys)!=width or tuple(order[number*width:(number+1)*width])!=keys
                or len(set(ids))!=len(keys) or len(images)!=len(ids)):
            reason="different-views"
        elif request["instructions_sha256"]!=signature:
            reason="different-instrument"
        elif not current:
            reason="historical-attachment"
        elif extras:
            reason="detail-in-records"
        elif j!=2+number:
            reason="intervening-service"
        elif (canonical(expected)!=canonical(actual) or
                prior is not None and prior>request["dispatched_monotonic_seconds"]):
            reason="different-records"
        else:
            valid+=1
            if number+1==len(indices):
                continue
            ack=receipts.get(j,{})
            items=(request.get("output") or {}).get("records") or []
            if (ack.get("accepted")!=list(keys) or ack.get("violations") or ack.get("conflict")
                    or [q.get("object_id") for q in items]!=list(keys)
                    or [q.get("evidence_image_id") for q in items]!=list(ids)
                    or not set(ids)<=set(ack.get("source_ids",()))
                    or not request["return_monotonic_seconds"]<=ack.get("t",-1)):
                reason="prior-not-accepted"
                continue
            expected.extend(items)
            prior=ack["t"]
    return Context(valid,len(indices),reason,tuple(indices),details,stored)


def lower_span(sample,legs,k):
    """Lower exposed duration of the first k valid jobs, at given leg times.

    The k-th query can hide its remainder in the NEXT mandatory movement
    if k is smaller than the number of primary observations.
    There is no free extra leg after the end of a complete stream.
    """
    t,u=sample["duration"],sample["write_s"]
    if (len(t)!=len(u) or len(t)>len(legs)+1 or not 0<=k<=len(t)
            or any(dt<0 or not isfinite(dt) for dt in legs)
            or any(not 0<=b<=a or not isfinite(a) for a,b in zip(t[:k],u[:k]))):
        raise ValueError("Unsupported service bound")
    return sum(t[:k])-sum(min(s-p,d) for s,p,d in zip(t[:k],u[:k],legs))


def mark(panel,flags):
    """A view for the width decision only. Preserve failures and raw records.

    Keep the original indexing, including unpaired recovery witnesses. An
    ineligible *successful* timing cannot support the strict side. Failure
    and conflict pressure still reaches the original comparison.
    """
    result=[]
    for row in panel:
        item=dict(row)
        for kind in ("each","together"):
            updated=[]
            for i,x in enumerate(row[kind]):
                c=flags[row["block"],kind,i]
                if not isinstance(c,Context) or c.size!=len(x["duration"]):
                    raise ValueError("Unpaired context")
                if x["status"]=="complete" and not c.exact:
                    x=dict(x,scope="different-prefix")
                updated.append(x)
            item[kind]=updated
        result.append(item)
    return result
