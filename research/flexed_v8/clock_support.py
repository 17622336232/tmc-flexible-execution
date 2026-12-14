"""Optional evidence requirement for a *new* two-ID overlap credit.

Never infer an attachment shape, direction or read time from a future
answer. No source discovery or I/O in the decision loop. The inputs are
annotated offline from permitted, earlier, sealed request metadata.
"""
from collections import defaultdict
from math import isfinite
from statistics import mean


def checked(history,order,opt,*,allow_four=False):
    """Match every exposed pair to one prior opportunity, including aborts."""
    rows=history.get("read_pairs",())
    heads=history.get("two_released",())
    if not rows or len(rows)!=len(heads):
        return False
    universe={"D"+k[1:] for k in order}
    seen=set()
    def number(t):
        return type(t) in (int,float) and isfinite(t) and 0<t<=opt["service_bound"]
    for row,head in zip(rows,heads):
        key=row.get("layout"),row.get("block"),row.get("call")
        times=row.get("times")
        sizes=row.get("images")
        names=row.get("observed")
        other=row.get("other")
        code=row.get("status")
        if (not all(isinstance(k,str) and k for k in key[:2])
                or type(key[-1]) is not int or key[-1]<1 or key in seen
                or key!=(head.get("group"),head.get("block"),head.get("call"))
                or type(times) is not list or len(times) not in (1,2)
                or any(not number(t) for t in times)
                or not number(head.get("duration")) or head["duration"]!=times[0]
                or code not in ("complete","timeout","network_error")
                or (len(times)==1 and (code=="complete" or head.get("status")!=code))
                or (len(times)==2 and head.get("status")!="continues")
                or type(names) is not list or len(names)!=len(times)
                or not all(type(k) is str and k in universe for k in names+[other])
                or names[0]==other or names!=[names[0],other][:len(times)]
                or type(sizes) is not list or len(sizes)!=len(times)
                or any(type(n) is not int for n in sizes)
                or sizes[0] not in ((3,4) if allow_four else (3,)) or sizes[-1] not in (3,4)):
            return False
        seen.add(key)
    return True


def strata(rows,first,second,quote,photos,opt):
    """Use both possible assignments and every supported attachment shape.

    In a failed first slot the second attachment count is unknown. Retain
    that interruption once in each compatible scenario, never add their
    counts as if they were separate observations. Costs conditional on
    shared service shocks cancel on an interrupted path. Add one costly
    layout with a failed move AND one extra full read after each deletion.
    """
    low,high=min(photos),max(photos)
    fee=opt["compute_ms"]/1000.
    move=quote["transfer_high"]+high
    reference=quote["reference_floor"]+low
    start=quote["access_and_return"]
    leg=quote["credited_leg"]
    charge=opt["photo_bound"]+opt["service_bound"]+2*opt["check_bound"]
    loss=quote["extra_layout_s"]-charge
    floor=max(4,opt["min_rows"])
    if not (all(isfinite(x) and x>0 for x in (low,high,fee,move,reference,leg,charge))
            and isfinite(start) and isfinite(loss)):
        return dict(why="invalid-conditional-cost")
    def price(a,b):
        return start+max(0.,reference-a)-move+min(leg,max(0.,b-2*fee))
    points=[]
    for shape in ((3,3),(3,4)):
        for only_matching in (False,True):
            by_layout=defaultdict(list)
            complete=set()
            bad=0
            for row in rows:
                shape_seen=tuple(row["images"])
                if shape_seen!=shape[:len(shape_seen)]:
                    continue
                if only_matching and {row["observed"][0],row["other"]}!={first,second}:
                    continue
                g=row["layout"]
                if row["status"]!="complete":
                    by_layout[g].append(0.)
                    bad+=1
                    continue
                a,b=row["times"]
                complete.add(g)
                by_layout[g].append(min(price(x,y) for x in (a,b) for y in (a,b)))
            values=[mean(by_layout[k]) for k in sorted(by_layout)]
            # Min over no deletion and one complete layout deletion.
            # Omitting the largest deletes the most favorable layout.
            bound=None
            if len(complete)>=floor:
                total=sum(values)+loss
                bound=min(total/(len(values)+1),(total-max(values))/len(values))-3*fee
            points.append(dict(images=list(shape),exact=only_matching,layouts=len(by_layout),
                     complete_layouts=len(complete),interruptions=bad,lower_s=bound))
    worth=[v["lower_s"] for v in points]
    if None in worth:
        return dict(why="insufficient-comparable-reads",strata=points,recovery_s=charge)
    return dict(why="priced",lower_s=min(worth),strata=points,recovery_s=charge)


def restrict(s,first,second,h,goals,opt,quote):
    """Only tighten a paired decision. Do not promote a rejected price.

    Some terminal decisions do not need any overlap of a speculative
    inter-ID leg. Establish that separately with all its credits disabled.
    Otherwise require direction- and shape-robust support. The unguarded
    estimate remains an upper bound on the new evidence for switching.
    """
    from .many_released import estimate
    if quote.get("why")!="measured" or "credited_leg" not in quote:
        return quote
    if not checked(h,s.order,opt):
        return dict(why="unverified-paired-source")
    change=quote["gain_s"]
    if not isfinite(change) or quote["extra_risk"]!=0. or change<=opt["margin"]:
        return dict(quote,support="no-new-credit")
    base=estimate(s,first,(second,first),h,goals,opt,withhold=(0,))
    if (base.get("why")=="measured" and base.get("extra_risk")==0.
            and isfinite(base["serial_s"]) and base["serial_s"]>opt["margin"]):
        return dict(base,gain_s=min(base["serial_s"],change),support="independent-serial",
              unguarded_s=change,conditional_credit_used=False)
    evidence=strata(h["read_pairs"],first,second,quote,h["photos"],opt)
    if evidence["why"]!="priced":
        return dict(evidence,unguarded_s=change,conditional_credit_used=False)
    return dict(quote,support="matched-both-widths",unguarded_s=change,comparison=evidence,
                conditional_credit_used=True,gain_s=min(change,evidence["lower_s"]))
