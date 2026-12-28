"""Full trajectory and receipt checks. Event sensors have no online qualification."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
from scripts import flexed_v8_compression_lab as lab
from scripts.flexed_v8_slot_report import validate
from scripts.flexed_v8_chronology import context,first,save
from scripts.flexed_v8_compare_checks import issued
from scripts.flexed_v8_integrated_report import compare
from scripts.flexed_v8_slot_series import identity,probe
from scripts.flexed_v8_integrated_trials import design,PHASES

NAMES=("flexed","prior","srdrone","typefly","frozen","always")


def sources(root):
    path=root/"slots01.jsonl"
    tag=lab.series.signature(archived_launcher=root/"slots01-launcher.py")
    archive,_=lab.series.sealed(path,list(probe.tasks()),tag)
    validate(archive,list(probe.tasks()))
    path=root/"chronology01.jsonl"
    meta,=first.lines(Path(str(path)+".times"))
    if meta["sha"]!=first.digest(path) or meta["build"]!=lab.chrono.build():
        raise ValueError("Old trials changed")
    a=[r for r in first.lines(path) if r["cutoff"]==80 and r["variant"]=="independent"]
    b=[r for r in context(80)[1] if r["arm"] in ("srdrone","typefly")]
    return [dict(r,arm="prior" if r["arm"]=="flexed" else r["arm"]) for r in archive+a+b]


def verified(v):
    if v["actual_requests"] or not v["complete"]:
        raise ValueError("Not a verified simulation")
    issued(v)
    ticks=v["clock_receipts"]
    if (v["observed"]!=[g for g,d,u,h in ticks] or
        abs(6+sum(item[1] for item in ticks)-v["overlap"]-v["wait"]-v["cpu_hidden_ms"]/1000)>2e-5):
        raise ValueError("Clock inconsistency")
    for i,(group,d,w,h) in enumerate(ticks):
        if lab.charge(v["task"],v["phase"],group,v["observed"][:i])!=(d,w,h):
            raise ValueError("Wrong virtual charge")
    joined=[]
    for q in v["compression"]:
        j=q["step"]-2
        if q["why"]=="joint-limit" and q["selected"]=="keep":
            continue
        prefix=[r[0] for r in v["observed"][:j] if len(r)==1]
        if not (j in (1,2) and len(prefix)==j and q["visible"]==prefix
                and len(q["known_times"])==j and q["reference"]["ok"] and q["proof"]["ok"]
                and q["layout_count"]>=4 and q["issued"]==list(probe.source.PREFIX[j:])):
            raise ValueError("Missing evidence or conditional plan")
        for (_,d,w,h),(a,b) in zip(ticks[:j],q["known_times"]):
            if abs(w-a)+abs(d-w-b)>1.e-6:
                raise ValueError("Price anticipated a future service")
        if q["selected"]=="join":
            if v["arm"]!="always":
                s=q["scores"]["join"]
                if not s["accepted"] or s["gain_s"]<=.25 or s["risk_delta"]>0:
                    raise ValueError("Unpriced intervention")
            if q["algorithm_ms"]>40 or q["issued"]!=v["observed"][j]:
                raise ValueError("Joint decision not executed")
            joined.append(j)
    groups=[i for i,g in enumerate(v["observed"]) if 1<len(g)<4 and g[0].startswith("S")]
    if joined!=groups or len(joined)>1:
        raise ValueError("Unissued group")
    return joined


def check(rows):
    prefixes=defaultdict(set)
    checks=Counter()
    for r in rows:
        if not r["complete"]:
            checks[r["task"],r["arm"],"failure"]+=1
            continue
        turns=verified(r)
        reason=("after-%d"%turns[0] if turns else "retain")
        checks[r["task"],r["arm"],reason]+=1
        if not r.get("clipped"):
            for d in r["compression"]:
                if d["why"]=="joint-limit":
                    continue
                prefix=tuple((round(a,6),round(b,6))for a,b in d["known_times"])
                # The reviewed delegation fixes the first move. At first
                # release only the data at that pose can condition a quote.
                if d["step"]==3:
                    observed=tuple((r["mask"][int(k[1:])-1],k) for k in d["visible"])
                    prefixes[(r["task"],r["arm"],prefix,observed)].add(d["selected"])
    if not prefixes or any(len(s)!=1 for s in prefixes.values()):
        raise ValueError("Different choices for common histories")
    return [dict(task=n,method=m,decision=d,positions=count) for (n,m,d),count in sorted(checks.items())]


def group_type(phase):
    if phase in PHASES:
        return "fixed"
    if phase in probe.CONDITIONS:
        return "location"
    return phase


def compute(rows,methods=NAMES):
    sets=defaultdict(list)
    for r in rows:
        sets[group_type(r["phase"])].append(r)
    out=[]
    indexed={}
    for r in rows:
        key=identity(r)
        if key in indexed:
            raise ValueError("Duplicate leaf")
        indexed[key]=r
    for flag,seq in sets.items():
        for v in compare(seq,modes=methods,reverse=()):
            if v["weight"]!="design" or (flag.startswith("timed-") and (v["task"] or v["clock"]!="all")):
                continue
            if v["clock"]!="all" and v["task"]:
                continue
            arm=v["arm"]
            cells=[r for r in seq if r["arm"]==arm and v["task"] in (0,r["task"])
                   and v["clock"] in ("all",r["phase"])]
            actions=[a for r in cells for a in r.get("compression",[])]
            joins=[d for d in actions if d["selected"]=="join"]
            out.append(dict(v,study=flag,joined=len(joins),analyzed=len(actions),
                   reused=arm in ("prior","srdrone","typefly"),
                   proposal_ms=max((a["algorithm_ms"] for a in actions),default=0.),
                   cost_capped=v["rows"]-v["delivered"]))
    return out


def summarize(rows):
    for r in rows:
        if r["arm"] not in ("flexed","prior","always","frozen"):
            continue
        if r["task"] or r["clock"]!="all" and r["arm"]!="flexed":
            continue
        print(r["study"],r["clock"],r["arm"],r["joined"],r["cost_capped"],
              *[round(r[k],3) if r[k] is not None else None for k in ("total_s","wait","calls")])


def report(path,prefix):
    rows,times=lab.series.sealed(path,list(lab.tasks()),lab.signature())
    events=check(rows)
    prev=sources(path.parent)
    if Counter(identity(v)[:-1] for v in rows)!=Counter(identity(v)[:-1] for v in prev):
        raise ValueError("Wrong references")
    panel=prev+[dict(r,arm="flexed" if r["arm"]=="responsive" else r["arm"]) for r in rows]
    stem=compute(panel)
    summarize(stem)
    save(prefix,"SELECTIONS",events)
    save(prefix,"PERFORMANCE",stem)
    save(prefix,"WALL",times)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("prefix",type=Path)
    a=p.parse_args()
    report(a.path,a.prefix)
