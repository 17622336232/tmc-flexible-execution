"""All cells retained, exact design weighting after receipt verification."""
from argparse import ArgumentParser
from collections import Counter
from statistics import mean
import json
from pathlib import Path

from scripts.flexed_v8_bundle_control import (plans,one,jobs,PHASES,CAMPUS,ROWS,FIXTURES,
                                              design,product,digest)
from scripts.flexed_v8_mixed_results import lines,joined,save

SEALED="90caced2a0d1048f117382f49dcb323df233b2bf2578c8e6fc73c473cc83ebaa"
BASE=Path("outputs/flexed-v8/mixed-01")
ARMS=("srdrone","typefly","reverse-srdrone","reverse-typefly","automatic","due","front",
      "bundle","whole-initial","whole","last","local","prefetch")


def key(x):
    return x["task"],x["mask"],x["fixture"],x["phase"],x["arm"]


def read(path,p):
    if digest(path)!=SEALED:
        raise ValueError("Registered flight trace has changed")
    rows=lines(path)
    data={key(r):r for r in rows}
    if len(rows)!=len(data) or set(data)!=set(jobs(p)):
        raise ValueError("Missing, repeated or additional action")
    old=joined(BASE,BASE/"support01.jsonl")
    for (n,m,t,k),v in old.items():
        if n not in CAMPUS and k.split("-")[-1] in ("srdrone","typefly"):
            data[n,m,"",t,k]=v
    return data


def prefix_check(r,seen):
    n,m,f,t,a=key(r)
    look=r.get("lookups",())
    if not look:
        if a in ("automatic","front","due","bundle","last","local"):
            raise ValueError("Omitted observation opportunities")
        return
    expected=list(range(1,r["calls"]+1))
    actual_slots=[q[0] for q in look]
    # With an independent-view offer, an already issued whole row
    # supersedes the optional singleton-pair check. Verify this from the
    # recorded quote, full first dispatch and live outcome. No action or
    # estimated CPU value is inserted for the skipped check.
    if (2 not in actual_slots and r.get("width")==4 and r.get("first",{}).get("changed")
            and r["first"]["why"]=="paired-bound" and r.get("observed")
            and len(r["observed"][0])==4 and set(r["observed"][0])=={"S1","S2","S3","S4"}
            and r["calls"]==1+len(r["observed"]) and r["reviewed"] and not r.get("packed")):
        expected.remove(2)
        head=(n,t,a,2,(),())
        record=("whole-row-quote",tuple(r["observed"][0]))
        if seen.setdefault(head,record)!=record:
            raise ValueError("Different first dispatch without new information")
    if actual_slots!=expected:
        raise ValueError("A decision slot disappeared")
    for j,stage,at,visible,options,choice in look:
        prefix=tuple(tuple(q) for q in r["observed"][:max(0,j-2)])
        actual=[k for q in prefix for k in q]
        if (stage=="mixed-offer" and sorted(visible)!=sorted(actual) or
                stage=="bundle-check" and (visible or at or options or choice) or
                choice and (choice not in options or choice!=r["observed"][j-2])):
            raise ValueError("The decision used an unreturned result")
        if any(set(q)&set(actual) or len(set(q))!=len(q) or not 2<=len(q)<=4 for q in options):
            raise ValueError("Ineligible repeat or group width")
        def known(k):
            return m[int(k[1:])-1] if k[0]=="S" else (f[int(k[1:])-1] if f else "read")
        # Never derive visibility from a reported set or condition on a
        # selection. The actual prefix includes every previous observation.
        info=n,t,a,j,prefix,tuple((k,known(k)) for k in actual)
        event=(stage,at,options,choice,None if j==1 else r["observed"][j-2])
        if seen.setdefault(info,event)!=event:
            raise ValueError(("Future-dependent observation",info,seen[info],event))


def check(data):
    seen={}
    for (n,m,f,t,a),r in data.items():
        if (not r["complete"] or r.get("clipped") or r.get("supported") or r["legs"][-1]!="H"
                or r["missing"] or r["thin"] or r["elapsed"]>720 or r["calls"]>14
                or n in CAMPUS and (not r.get("reviewed") or not isinstance(r.get("reported"),int))):
            raise ValueError(("Invalid delivery or unsupported motion",n,m,f,t,a))
        if a=="automatic" and (r["packed"] or r["width"]!=(4 if n in ROWS else 1)):
            raise ValueError("An intervention entered the reference")
        if "observed" in r:
            prefix_check(r,seen)
        if a=="local" and n==86 and r["packets"][0]!=["S1","D1"]:
            raise ValueError("The independent first pair was skipped")
    return len(seen)


def interventions(data):
    # Re-price a unique intervention once for duplicated controls with
    # identical observations, issue order and route. Keep fixture outcomes.
    picked={}
    for idx,r in data.items():
        if r.get("packed"):
            mark=(idx[:4],tuple(r["legs"]),tuple(map(tuple,r["observed"])),tuple(map(tuple,r["packets"])))
            picked.setdefault(mark,idx)
    return list(picked.values())


def slow(data,p,path):
    with path.open("x") as out:
        for n,m,f,t,a in interventions(data):
            v=one(p[n],m,f,t,a,duration=16.)
            print(json.dumps(dict(v,task=n,fixture=f,arm=a),allow_nan=False),file=out,flush=True)


def verify_slow(data,path):
    extra=lines(path)
    keys=interventions(data)
    if [key(v) for v in extra]!=keys:
        raise ValueError("Sensitivity panel changed")
    for r,k in zip(extra,keys):
        a=data[k]
        error=r["elapsed"]-a["elapsed"]-(r["packed"]*16.-a["packed_s"])
        if (not r["complete"] or not r["reviewed"] or r["thin"] or r["missing"]
                or any(r.get(v)!=a.get(v) for v in
                ("reported","calls","shots","legs","observed","packets","lookups"))):
            raise ValueError(("A service change moved its successor",k,error))
        stable=not r["clipped"] and r["pending_actions"]==a["pending_actions"] and abs(error)<=.1
        if not stable and not (r["clipped"] and r["reason"]=="calculation-limit"
                               and r["action"]=="wait" and a["action"]!="wait"):
            raise ValueError(("Unaccounted timing shift",k,error))
        yield dict(task=k[0],mask=k[1],fixture=k[2],clock=k[3],control=k[4],calls=a["packed"],
                   seconds=a["elapsed"],slow=r["elapsed"],residual_s=error,linear=stable,
                   blocked_by_cpu=r["clipped"],peak_ms=r["peak_ms"],before=a["action"],after=r["action"])


def panel(data,key,arm):
    n=key[0]
    if key+(arm,) not in data:
        if arm.startswith("reverse-"):
            arm=arm[8:]
        elif arm=="prefetch" and n!=84 or n in ROWS or n==84 and arm in ("front","bundle","whole","whole-initial"):
            arm="automatic"
        else:
            raise ValueError((key,arm))
    return data[key+(arm,)]


def tasks(data):
    for n,masks in design().items():
        for clock in ("all",*PHASES):
            side=FIXTURES if n in CAMPUS else ("",)
            cells=[(n,m,f,t) for m,f,t in product(masks,side,PHASES) if clock in (t,"all")]
            fixed={}
            for arm in ARMS:
                rows=[panel(data,k,arm) for k in cells]
                def avg(label):
                    return mean(v.get(label,0) for v in rows)
                fixed[arm]=dict(task=n,clock=clock,arm=arm,cells=len(set(cells)),source=rows[0]["arm"],
                    elapsed=avg("elapsed"),wait=avg("wait"),calls=avg("calls"),motion=avg("travel"),
                    shots=avg("shots"),mixed=avg("mixed"),groups=avg("packed"),group_service=avg("packed_s"),
                    discovery_ms=avg("checks_ms") if "checks_ms" in rows[0] else None,
                    cpu_ms=avg("cpu_ms") if "cpu_ms" in rows[0] else None)
            for a,row in fixed.items():
                def delta(k):
                    return fixed[k]["elapsed"]-row["elapsed"]
                def stop(k):
                    return (delta(k)+row["group_service"])/row["groups"] if row["groups"] else None
                yield dict(row,gain=delta("automatic"),vs_whole=delta("whole"),
                           vs_tree=delta("srdrone"),vs_script=delta("typefly"),vs_strong=delta("reverse-srdrone"),
                           limit_standard=stop("automatic"),limit_tree=stop("srdrone"),limit_whole=stop("whole"))


def totals(table):
    for t,a in product(("all",*PHASES),ARMS):
        rows=[r for r in table if r["clock"]==t and r["arm"]==a]
        if len(rows)!=7:
            raise ValueError("Missing family")
        avg=lambda v:mean(r[v] for r in rows)
        nums=("elapsed","wait","calls","shots","motion","groups","mixed","gain","vs_whole",
              "vs_tree","vs_script","vs_strong")
        yield dict(arm=a,clock=t,**{k:avg(k) for k in nums},
                   wins_tree=sum(r["vs_tree"]>.05 for r in rows),
                   wins_strong=sum(r["vs_strong"]>.05 for r in rows),
                   wins_script=sum(r["vs_script"]>.05 for r in rows))


def omission(table):
    for a in ARMS:
        for leave in design():
            left=[r for r in table if r["task"]!=leave and r["arm"]==a and r["clock"]=="all"]
            yield dict(arm=a,omitted=leave,**{k:mean(r[k] for r in left)
                       for k in ("elapsed","gain","vs_tree","vs_script","vs_strong","vs_whole")})


def interaction(table):
    rows={(r["task"],r["clock"],r["arm"]):r for r in table}
    for k,t in product(design(),("all",*PHASES)):
        a,b,c,d=[rows[k,t,q]["elapsed"] for q in ("automatic","due","front","bundle")]
        yield dict(task=k,clock=t,normal=a,mixed_only=b,rest_only=c,both=d,
                   mixed_when_alone=a-b,mixed_after_packing=c-d,packing_when_alone=a-c,
                   packing_if_mixed=b-d,additional_gain=c-d-a+b,
                   whole_minus_both=rows[k,t,"whole"]["elapsed"]-d)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("name")
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    prefix=args.folder/args.name
    source=plans()
    data=read(args.folder/"trial01.jsonl",source)
    print("Visible prefixes",check(data),len(interventions(data)),flush=True)
    path=prefix.with_suffix(".jsonl")
    if not args.read:
        slow(data,source,path)
    tests=list(verify_slow(data,path))
    table=list(tasks(data))
    save(prefix,"TEST",tests)
    save(prefix,"TASKS",table)
    save(prefix,"MATRIX",totals(table))
    save(prefix,"OMIT",omission(table))
    save(prefix,"INTERACTION",interaction(table))
    print(len(data),"checked",max(abs(x["residual_s"]) for x in tests))
