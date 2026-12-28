"""Sealed sensor-clock audit. Only time intervals are exported to the simulator."""
from collections import defaultdict,Counter
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
from scripts.flexed_v8_cross_version import VERSIONS,table,collect,ARMS,NAMES
from scripts.flexed_v8_mission_protocol import BASE,digest,read
from research.flexed_v8.referee import lines
from research.flexed_v8.attachments import shown_ids

PREFIX=tuple("S"+str(i+1) for i in range(4))


def clocks(j):
    total=j["return_monotonic_seconds"]-j["dispatched_monotonic_seconds"]
    write=j.get("connection_phase_seconds",{}).get("submitted")
    if (not isfinite(total) or total<=0 or
            write is not None and not (isfinite(write) and 0<=write<=total)):
        raise ValueError("Invalid clock")
    return total,write


def match(jobs,receipts):
    """The raw read and image hashes are compared here, never policy inputs."""
    stream=[]
    roles=[]
    photos=[]
    outcomes=[]
    width=None
    for k,j in enumerate(jobs[1:5],2):
        d=j["input"]
        asked=d.get("question_photos") or ()
        sites=tuple(p["view"] for p in asked)
        width=width or len(sites)
        if width not in (1,4) or sites!=PREFIX[len(photos):len(photos)+width]:
            return "not-consecutive",None
        total,write=clocks(j)
        if write is None or not write<total or j.get("error"):
            return "unreturned",None
        ids=[p["image_id"] for p in asked]
        if (len(set(ids))!=width or shown_ids(d)!=ids or d.get("current_image_id")!=ids[-1]
                or len(j["image_sha256"])!=width or d.get("instrument")):
            return "changed-attachments",None
        raw=j.get("output") or {}
        if set(raw)!={"records"} or len(raw["records"])!=width:
            return "nonstandard-response",None
        keyed={r.get("object_id"):r for r in raw["records"]}
        if set(keyed)!=set(sites) or tuple(receipts.get(k,()))!=sites:
            return "incomplete",None
        for p in asked:
            claim=keyed[p["view"]]
            if (p["object_id"]!=p["view"] or p["image_id"]!=claim.get("evidence_image_id")
                or not claim.get("facts")):
                return "wrong-source",None
            roles.append((p["field"],j["instructions_sha256"]))
            outcomes.append(claim["facts"])
        photos.extend(j["image_sha256"])
        stream.append((total,write))
        if len(photos)==4:
            if len(set(roles))!=1:
                return "mixed-roles",None
            return ("single" if width==1 else "four"),(roles[0],tuple(outcomes),tuple(photos),tuple(stream))
    return "short-or-absent",None


def audit():
    series=defaultdict(list)
    raw=[]
    pairs={}
    coverage=[]
    cohorts=0
    attempts=0
    for batch,version,start,tasks in VERSIONS:
        for n,t,arms in collect(table(batch),version,start,tasks):
            folder=BASE/("row-cross%d"%n)
            cfg=read(folder/"registration.json")["config"]
            code=81+NAMES.index(t)
            if code!=84 and cfg["instruction"]!=read(BASE/("row-cross%d"%code)/"registration.json")["config"]["instruction"]:
                raise ValueError("Changed task")
            routes=defaultdict(list)
            for name in ARMS:
                home=folder/name
                seals=read(home/"digests.json")
                def source(file):
                    key="private/robot/"+file+".jsonl"
                    if digest(home/key)!=seals[key]:
                        raise ValueError("Changed raw source")
                    return lines(home/key)
                jobs=source("model_calls")
                accepted={x["call"]:x.get("accepted",[]) for x in source("scheduler") if x["event"]=="receipt"}
                if len(jobs)!=arms[name]["dispatched"]:
                    raise ValueError("Lost attempts")
                cohorts+=1
                for idx,j in enumerate(jobs,1):
                    if (j["model"]!="gpt-6.1-terra" or j["reasoning_effort"]!="medium"
                        or idx!=j["logical_job_attempt"]):
                        raise ValueError("Unregistered dispatch")
                    attempts+=1
                    q=j["input"].get("question_photos") or ()
                    if not q:
                        continue
                    kinds=set(p["view"][0] for p in q)
                    key=("".join(sorted(kinds)),len(q))
                    duration,up=clocks(j)
                    series[key].append((duration,up,bool(j.get("error"))))
                reason,value=match(jobs,accepted)
                if value:
                    routes[reason].append((name,value))
                coverage.append(dict(position=n,task=code,arm=name,first=reason))
            for (a,x),(b,y) in product(routes["single"],routes["four"]):
                if x[:2]!=y[:2]:
                    coverage.append(dict(position=n,task=code,arm=a+"-"+b,first="inconsistent"))
                    continue
                key="timed-%d-%s-%s"%(n,a,b)
                single=x[3]
                full=y[3][0]
                if key in pairs or code==84:
                    raise ValueError("Inapplicable timing")
                pairs[key]=(code,single,full)
                raw.append(dict(position=n,task=code,clock=key,earlier=n<=80,
                     same_images=x[2]==y[2],each_s=round(sum(v for v,u in single),6),
                     four_s=round(full[0],6),last_s=round(single[-1][0],6),
                     min_question_gap_s=round(sum(u for v,u in single[:3])+single[-1][0]-full[0],6),
                     all_slow=all(v>=9.25 for v,u in single)))
    if cohorts!=68 or attempts!=341:
        raise ValueError("Incomplete three-wave comparison")
    costs=[]
    for (role,width),values in sorted(series.items()):
        visible=[(s,u) for s,u,err in values if not err and u is not None]
        after=[s-u for s,u in visible]
        costs.append(dict(role=role,width=width,attempts=len(values),errors=sum(err for s,u,err in values),
             no_write=sum(u is None for s,u,e in values),observed=len(after),
             slow=sum(s>=9.25 for s,u in visible),no_window=sum(t<=0 for t in after),
             min_window_s=round(min(after),6) if after else None,
             median_window_s=round(median(after),6) if after else None))
    return pairs,dict(TIMINGS=costs,SOURCES=raw,COVERAGE=coverage)


if __name__=="__main__":
    data,tables=audit()
    print(*tables["TIMINGS"],sep="\n")
    print(*tables["SOURCES"],sep="\n")
    print(Counter(r["first"] for r in tables["COVERAGE"]))
