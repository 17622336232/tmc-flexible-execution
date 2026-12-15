"""Offline width and stage sensitivity on an immutable pre-request history."""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import median

from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from research.flexed_v8.packet_risk import counts,stress,validated
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE


def records(h):
    keys={}
    def record(sig,p):
        if sig in keys:
            raise ValueError("Ambiguous clock support")
        keys[sig]=p
    for r in h["mobile"]:
        if r["role"]=="S" and r["n"] in (2,3) and not r["block"].endswith("/original"):
            record((r["block"].split("/")[0],1,r["duration"]),r)
    for w,b in ((2,"adjacent_surveys"),(3,"triple_surveys")):
        for packet in h[b]:
            if packet.get("source_kind")=="returned-packet":
                record((packet["group"],w,packet["duration"]),packet)
    groups={k[0] for k in keys}
    rows=[]
    for path,sig in h["sources"].items():
        f=Path(path)
        if f.name!="model_calls.jsonl" or f.parents[3].name not in groups:
            continue
        g=f.parents[3].name
        method=f.parents[2].name
        if digest(f)!=sig:
            raise ValueError("Missing prior")
        for job in lines(f):
            data=job["input"]
            req=data.get("pending_surveys") or ()
            width=len(req) or 1
            duration=job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"]
            key=(g,width,duration)
            if key not in keys:
                continue
            row=keys.pop(key)
            now={v["station"] for v in req} if req else {data["geometry"]["station"]}
            need={v for v in data["scene_conditions"]["service_poses"] if v.startswith("S")}
            past={v["object_id"] for v in data["records"] if type(v.get("facts",{}).get("cracked")) is bool}
            if (width==1 and row["block"]!=g+"/"+method or
                    not now<=need or not past<=need or len(now)!=width or now&past):
                raise ValueError(("Ambiguous position",g,method,now,past))
            stage="first" if not past else "last" if now|past==need else "middle"
            expired=bool(job.get("error"))
            if (not isfinite(duration) or duration<=0 or
                    (width==1 and expired!=(row["status"]!="complete")) or
                    (width>1 and expired!=(row["status"]=="deadline"))):
                raise ValueError("Mismatched service")
            rows.append((g,method,width,stage,len(job["image_sha256"]),expired,duration))
    if keys:
        raise ValueError(("Unbound service times",len(keys)))
    return rows


def by_layout(rows,subset):
    groups={r[0]:Counter() for r in rows}
    for g,method,w,stage,n,miss,d in rows:
        if subset=="after" and stage=="first" or subset=="three" and n!=3:
            continue
        groups[g][w,miss]+=1
    return groups


def summary(rows):
    table=[]
    for width in (1,2,3):
        for stage in ("first","middle","last","after","all"):
            q=[v for v in rows if v[2]==width and (stage=="all" or
               (v[3]!="first" if stage=="after" else v[3]==stage))]
            success=[v[-1] for v in q if not v[-2]]
            table.append(dict(width=width,stage=stage,layouts=len({v[0] for v in q}),n=len(q),
                      failures=len(q)-len(success),median=median(success) if success else None,
                      longest=max(success,default=None)))
    return table


def compare(rows,h,widths,*,minimum):
    """Keep both failure hypotheses, including an adverse missing outcome.

    Only conditional comparisons drop the identical first request, on both
    sides. A one-extra-incident stress does not overwrite an observed label.
    """
    direct=by_layout(rows,"all")
    _,expected=validated(h,minimum)
    if expected!=direct:
        raise ValueError("Reconstruction does not match the archived full sample")
    out={}
    for label,part in (("pooled",widths),("three",widths[1:]),("after",widths[1:])):
        if label!="pooled" and (widths[0]!=1 or not widths[1:] or any(w>2 for w in widths)):
            raise ValueError("Conditional comparison requires the same opening and 3-image support")
        sample=counts(by_layout(rows,"all" if label=="pooled" else label))
        out[label]=stress(part,sample,minimum=minimum)
        if label=="after":
            adverse=[]
            for group,n,failed in sample:
                m,c=dict(n),dict(failed)
                m[2]+=1
                c[2]+=1
                adverse.append((group,m,c))
            out["one_more_failure"]=stress(part,adverse,minimum=minimum)
    return out


def supported_deadlines(rows):
    """One historical comparison unit per layout. No new data for the policy."""
    return [dict(group=g,method=m,width=k,stage=s,attached=n,seconds=t,
                 other_sizes_same_group=sorted({q[2] for q in rows if q[0]==g and q[-2] and q[2]!=k}))
            for g,m,k,s,n,failed,t in rows if failed]


def time_effect(root,manifest,h,rows):
    from scripts.flexed_v8_prefix_choices import first
    # The fixed baseline determines the candidate before opening any
    # later events from the current task.
    base=first(root/"flexed",manifest,h)
    current=first(root/"flexed",manifest,h,recover=True)
    if not base["supported"] or not current["supported"]:
        return dict(supported=False)
    plan=current["decisions"]["early-group"]["widths"]
    if not plan or plan[0]!=1 or not any(w==2 for w in plan) or max(plan)>2:
        return dict(supported=False,why="no-common-first")
    stresses=compare(rows,h,plan,minimum=max(4,manifest["config"]["policy"]["min_rows"]))
    decisions=[]
    for variant,position in (("original",base),("rejoin",current)):
        proposals=position["decisions"]["flexed"].get("estimates",[])
        items=[r for r in proposals if r["widths"]==plan]
        if len(items)!=1:
            return dict(supported=False,why="no-supported-price")
        price=items[0]
        if abs(price["risk_delta"]-stresses["pooled"]["maximum"])>1.e-10:
            raise ValueError("A changed outage model cannot be substituted for the baseline")
        t=position["remaining"]
        effects={k:price["shared_s"]-t*j["maximum"] if j["supported"] else None for k,j in stresses.items()}
        decisions.append(dict(version=variant,widths=plan,seconds_left=t,
                              baseline=position["after_dispatch"]["flexed"],
                              reference_advance=position["after_dispatch"]["prefetch"]["selected"],
                              shared_s=price["shared_s"],adjusted_s=effects))
    return dict(supported=True,stresses=stresses,estimates=decisions)


def study(group):
    root=BASE/group
    manifest=read(root/"registration.json")
    cfg=manifest["config"]
    path=Path(cfg["history"])
    if digest(path)!=manifest["files"][str(path)]:
        raise ValueError("Unknown timing archive")
    h=read(path)
    rows=records(h)
    if any(g.startswith("row-dev") and g>=group for g,*_ in rows):
        raise ValueError("Future clock")
    effects=time_effect(root,manifest,h,rows)
    return dict(script=digest(Path(__file__)),group=group,history=digest(path),jobs=len(rows),
                table=summary(rows),incidents=supported_deadlines(rows),effects=effects,
                scope="Post-seal development sensitivity. Stage and width are observable before dispatch. "
                      "Conditional estimates keep identical starts. All registered failures remain in the full analysis. "
                      "One additional hypothetical incident is a stress test only.")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("group")
    cli.add_argument("--out",type=Path,required=True)
    opts=cli.parse_args()
    result=study(opts.group)
    write(opts.out,result)
    print("Complete historical jobs",result["jobs"],"interrupted",len(result["incidents"]))
    for k,v in result["effects"].get("stresses",{}).items():
        print(k,v["supported"],v.get("maximum"))
    for row in result["effects"].get("estimates",[]):
        print(row["version"],row["shared_s"],row["adjusted_s"])
