"""Use a *completed* native planning request to condition first-stream costs.

Never correct an in-flight service, a posterior over task facts or a timeout.
TLS durations here include the part before the TCP connection, as in the
camera archive. This module has no network submission capability.
"""
from dataclasses import dataclass
import json
from math import isfinite


def duration(v):
    return type(v) in (float,int) and isfinite(v) and v>0


@dataclass(frozen=True)
class SimulatedOpening:
    """An already observed opening on the host's isolated event camera."""
    tls: float


def completed(model):
    if getattr(model,"calls",0)!=1:
        return None
    experiment=getattr(model,"experiment",None)
    if experiment is None:
        receipt=getattr(model,"simulated_opening",None)
        if isinstance(receipt,SimulatedOpening) and duration(receipt.tls):
            return receipt.tls
        return None
    # Production transport commits its first log entry and the three
    # timestamps BEFORE returning the response. No polling or probes.
    if (experiment!="flexed-v8-simulation" or getattr(model,"role",None)!="robot"
            or getattr(model,"effort",None)!="medium"):
        return None
    try:
        path=model.log
        if path.name!="model_calls.jsonl" or path.is_symlink():
            return None
        with path.open("rb") as f:
            record=f.readline(1048576)
            if not record.endswith(b"\n") or f.read(1):
                return None
        r=json.loads(record)
        a,b=r["dispatched_monotonic_seconds"],r["return_monotonic_seconds"]
        c=r["connection_phase_seconds"]
        if (r["model"]=="gpt-6.1-terra" and r["experiment"]==experiment and
                r["logical_job_attempt"]==1 and
                r["role"]==model.role and r["reasoning_effort"]==model.effort and
                r.get("output") and not r.get("error") and not r["input"].get("question_photos")
                and not r["input"].get("records") and r["input"]["geometry"]["station"]=="H"
                and model.last_experiment_clock==(1,a,b) and duration(b-a)
                and duration(c["tls"]) and duration(c["submitted"]) and c["tls"]<=c["submitted"]<b-a):
            return c["tls"]
    except (KeyError,AttributeError,ValueError,TypeError,OSError,OverflowError):
        pass
    return None


def remember(work,model,task):
    """Local to the current Costs object, never added to shared history."""
    from time import perf_counter
    start=perf_counter()
    costs=work.robot.costs
    costs.opening_tls=None
    if (work.loop.step!=1 or not work.plan or work.loop.method!="flexed" or
            work.book.facts or task.get("records") or task.get("question_photos") or
            task.get("geometry",{}).get("station")!="H"):
        return
    value=completed(model)
    elapsed=perf_counter()-start
    if elapsed<=work.loop.options["compute_ms"]*.001:
        costs.opening_tls=value
    work.robot.log("connection-observation",step=work.loop.step,
            observed=costs.opening_tls,compute_s=elapsed)


def tag(block,kind,item):
    return block,kind,tuple(item["duration"]),tuple(item["write_s"])


@dataclass(frozen=True)
class History:
    # Timing support comes from all accepted comparable prefixes. Only
    # exact complete streams can receive a signed adjustment.
    range_by_field: dict
    opening: dict


def adapted(series,field,book,current,limit,minimum):
    """Paired residual model. A changed history, unsupported signal or
    impossible time restores the entire original comparison.
    """
    if not isinstance(book,History) or not duration(current):
        return series,dict(reason="no-opening")
    if field not in book.range_by_field:
        return series,dict(reason="no-role")
    lower,upper,support=book.range_by_field[field]
    if not lower<=current<=upper or support<minimum:
        return series,dict(reason="outside-support",support=support)
    from .panel_timing import typed
    changed={"each":0,"together":0}
    by={k:set() for k in changed}
    retained=0
    result=[]
    for row in series:
        if row["field"]!=field:
            result.append(row)
            continue
        item=dict(row)
        for kind in changed:
            values=[]
            for cell in row[kind]:
                prior=book.opening.get(tag(row["block"],kind,cell))
                if (not typed(cell) or cell["status"]!="complete" or
                        not duration(prior) or "recovered_s" in cell):
                    retained+=1
                    values.append(cell)
                    continue
                if len(cell["duration"])!=len(cell["write_s"]) or len(cell["duration"])!=(
                        1 if kind=="together" else 4):
                    return series,dict(reason="unverified-width")
                delta=current-prior
                before=[]
                after=[]
                for w,t in zip(cell["write_s"],cell["duration"]):
                    if (not duration(w) or not duration(t) or
                            not 0<w<t<=limit or not 0<w+delta<t+delta<=limit):
                        return series,dict(reason="outside-clock")
                    before.append(w+delta)
                    after.append(t+delta)
                changed[kind]+=1
                by[kind].add(row["block"])
                values.append(dict(cell,write_s=before,duration=after))
            item[kind]=values
        result.append(item)
    if min(map(len,by.values()))<minimum:
        return series,dict(reason="few-complete-streams",**changed)
    return result,dict(reason="conditioned",retained=retained,support=support,**changed)


def condition(series,field,costs,options):
    if not options.get("connection_history") or not options.get("program_calendar"):
        return series,{}
    book=costs.prior.get("first_streams",{}).get("network")
    values,log=adapted(series,field,book,getattr(costs,"opening_tls",None),
                       options["service_bound"],options["min_rows"])
    return values,dict(connection=log)
