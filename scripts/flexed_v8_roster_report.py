"""Matched event audit. Do not count a preliminary movement as an adopted image."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_roster_trials import key,assignments,lines,digest,TARGETS
from scripts.flexed_v8_goal_report import audit,save


def join(previous,enrolled):
    audit(previous)
    if [key(v) for v in enrolled]!=list(assignments()):
        raise ValueError("Changed enrolled trials")
    base=[dict(v,group=84,arm="off" if v["arm"]=="automatic" else v["arm"])
            for v in previous if v["arm"] in ("automatic","srdrone","typefly")]
    all_rows=base+enrolled
    if len(set(map(key,all_rows)))!=len(all_rows):
        raise ValueError("Cannot duplicate a test")
    cases=defaultdict(dict)
    for v in all_rows:
        cases[key(v)[:-1]][v["arm"]]=v
        if v["actual_requests"]:
            raise ValueError("Different experiment")
        if not v["complete"]:
            continue
        target=v["mask"].index("1")+1
        asked=v["observed"]
        if (v["thin"] or v["missing"] or v["legs"][-1]!="H" or not v["reviewed"]
            or asked[-2:]!=[["S%d"%target],["D%d"%target]] or
            any(len(g)!=1 or g[0][0]!="S" for g in asked[:-1]) or v["calls"]!=len(asked)+1):
            raise ValueError("Incomplete task or unregistered travel")
        if v["arm"]=="on":
            for q in v["pending"]:
                if q.get("roster")=="same-success":
                    if (q["at"]!=v["order"][-1] or q["broader"]<4 or q["same_position"]<=0
                        or q["chosen"] not in ("W","P") or
                            q["chosen"]=="P" and not q["certified"]):
                        raise ValueError("Unsupported flight credit")
    for cell in cases.values():
        if set(cell)!={"off","on","srdrone","typefly"}:
            raise ValueError("Missing comparator")
        x,y=cell["off"],cell["on"]
        if x["complete"] and y["complete"]:
            same=("observed","order","calls","reported","legs")
            if any(x[k]!=y[k] for k in same):
                raise ValueError("Different assignment")
            actions=lambda r:[(v["at"],v["chosen"]) for v in r["pending"] if v["chosen"]!="W"
                         and not v.get("roster")]
            if actions(x)!=actions(y):
                raise ValueError("Changed an unrelated flight")
    return cases


def table(cases):
    def time(v):
        return v["elapsed"] if v["complete"] else 720.
    for n in (0,*TARGETS):
        for group in ("overall","first","later","last"):
            def include(k,a):
                if n and k[0]!=n:
                    return False
                target="S%d"%(1+k[1].index("1"))
                order=a["off"]["order"]
                return (group=="overall" or group=="first" and target==order[0] or
                        group=="later" and target!=order[0] or group=="last" and target==order[-1])
            pairs=[q for k,q in cases.items() if include(k,q)]
            for a in ("off","on","srdrone","typefly"):
                q=[v[a] for v in pairs]
                def average(k):
                    if all(k in x for x in q):
                        return mean(x[k] for x in q)
                yield dict(task=n,goal=group,arm=a,positions=len(q),
                    completed=sum(v["complete"] for v in q),elapsed=mean(map(time,q)),
                    gain_active=mean(time(v[a])-time(v["on"]) for v in pairs),
                    **{k:average(k) for k in ("wait","travel","calls","shots","cpu_ms","best_first_s")},
                    P=sum(x.get("P",0) for x in q),adopted=sum(x.get("used",0) for x in q),
                    G=sum(x.get("G",0) for x in q),clipped=sum(x.get("clipped",0) for x in q),
                    unknown=sum(y.get("roster")=="insufficient-tail" for x in q for y in x["pending"]),
                    pooled=sum(y.get("roster")=="same-success" for x in q for y in x["pending"]))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("prefix",type=Path)
    args=p.parse_args()
    rows=list(table(join(lines(args.base),lines(args.archive))))
    print(digest(args.archive))
    save(args.prefix,"COMPARISON",rows)
    for r in rows:
        if not r["task"] and r["arm"]=="on":
            print(r["goal"],r["positions"],r["elapsed"],r["P"],r["adopted"])
