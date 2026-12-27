"""Supported service and travel histories. Only pre-mission observations."""
from collections import defaultdict
from statistics import median

from .mobile import distance


def camera_rows(bank,schema):
    """Select by instrument type, attachment count and request shape.

    A pre-upload timeout terminates that service and is retained. Keep the
    valid prefix of an incomplete sequence. Never infer a later reading.
    """
    first=schema.name("S1")
    if getattr(schema,"single_target",False):
        return []
    label="blocked" if first=="reading" else first
    result=[]
    for row in bank["series"]:
        if row["field"]!=first:
            continue
        for tag in ("each","together"):
            width=4 if tag=="together" else 1
            for sample in row[tag]:
                cells=sample["observations"]
                if len(cells)!=len(sample["duration"]) or len(cells)!=len(sample["write_s"]):
                    raise ValueError("Incomplete service clocks")
                for t,up,c in zip(sample["duration"],sample["write_s"],cells):
                    if c["scope"]!="instrument":
                        continue
                    result.append(dict(block=row["block"],n=width,field=label,
                                   duration=t,write_s=up,status=c["status"],outcome=c["outcome"],rank=0))
    return result


def calibrated(old,bank,schema,minimum,*,panel_only=False):
    """Freeze a hierarchy by observed coverage before the next call.

    Replace a past cohort, never append another vote for that same layout.
    Keep the original fallback for roles with insufficient matched clocks.
    """
    result=dict(old)
    rows=camera_rows(bank,schema)
    supports=defaultdict(set)
    for r in rows:
        if r["write_s"] is not None and r["status"]=="complete":
            supports[r["field"],r["n"]].add(r["block"])
    take={k for k,v in supports.items() if len(v)>=minimum and (not panel_only or k[1]>1)}
    want=lambda v:(v["field"],v["n"]) in take
    result["two_views"]=[r for r in old["two_views"] if not want(r)]+[r for r in rows if want(r)]
    if not panel_only:
        result["role_legs"]=bank["legs"]
        result["role_minimum"]=minimum
    result["stage_series"]=bank["series"]
    # This optional view only prices the very first contrast. In
    # particular, later clocks retain the original complete history.
    result.pop("first_streams",None)
    if "first_streams" in bank:
        result["first_streams"]=bank["first_streams"]
    result["observed_shapes"]=sorted(take)
    return result


def home_stress(costs,here,next_site,minimum):
    """Inner half of earlier per-layout home durations for each real origin.

    Apply only to a changed return origin. The default point estimate is
    retained as a separate scenario. This is an empirical perturbation,
    not an upper confidence interval or a guarantee of route feasibility.
    """
    if here==next_site:
        return 0.
    def band(k):
        span=distance(costs.goals[k],costs.goals["H"])
        measured=defaultdict(list)
        for v in costs.prior.get("role_legs",()):
            if v["roles"]==k[0]+"H" and abs(span-v["meters"])<=.03:
                measured[v["block"]].append(v["seconds"]+span-v["meters"])
        if len(measured)<minimum:
            return None
        ordered=sorted(median(v) for v in measured.values())
        i=(len(ordered)-1)//4
        return ordered[i],ordered[-i-1]
    a,b=band(here),band(next_site)
    point=costs.travel(here,"H")-costs.travel(next_site,"H")
    if not a or not b:
        return max(0.,point)
    return max(0.,point-(a[0]-b[1]))
