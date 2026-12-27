"""Audit past receipts and possible terminal services on an unchanged route.

The suffix is selected for diagnosis only, never an input to a controller.
There is no way to know a future non-trigger from its visible prefix.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

from scripts.flexed_v8_mixed_results import lines,digest,save

ROOT=Path("outputs/flexed-v8")


def read(path):
    return json.loads(path.read_text())


def sealed(base,name):
    p=base/name
    if not p.is_file() or digest(p)!=read(base/"digests.json").get(name):
        raise ValueError(("Unsealed record",base.name,name))
    return p


def robot(p,name):
    return sealed(p,"private/robot/"+name)


def occupancy(events,begin,end):
    """Nested native stops and hover messages are *inside* a physical leg."""
    active=None
    physical=0.
    for e in events:
        label=e["event"]
        if label in ("camera_start","move_start"):
            if active:
                raise ValueError("Concurrent physical actions")
            active=(label.split("_")[0],e["key"],e["t"])
        if label in ("camera_end","move_end"):
            if not active or active[:2]!=(label.split("_")[0],e["key"]) or e["t"]<active[2]:
                raise ValueError("Inconsistent physical action")
            physical+=max(0.,min(e["t"],end)-max(active[2],begin))
            active=None
    if active or physical>end-begin+1e-7:
        raise ValueError("Incomplete physical history")
    return physical


def exposed(receipts,i):
    known=set()
    current=()
    for e in receipts:
        if e["call"]>i:
            break
        if e["violations"] or e["conflict"]:
            return set()
        known.update(e["accepted"])
        current=e["remaining"]
    # For this control both roles must already be *necessary*. Freely
    # accessible independent views need not be necessary before an answer.
    return {k for k in current if k.startswith("S") or
            k.startswith("D") and "S"+k[1:] in known}


def questions(c):
    return [q["view"] for q in c.get("input",{}).get("question_photos",())]


def potential(n,base,a,grade):
    if not any(questions(c) for c in a):
        return
    s=lines(robot(base,"scheduler.jsonl"))
    receipts=[e for e in s if e["event"]=="receipt"]
    visible=[]
    for i in range(1,len(a)):
        if not questions(a[i]):
            continue
        ready=exposed(receipts,i)
        if {v[0] for v in ready}=={"D","S"}:
            visible.append(i)
    if not visible:
        return
    first=visible[0]
    common=dict(task=n,strict=grade["strict"],first=first+1,visible=" ".join(sorted(exposed(receipts,first))),
                opportunities=len(visible))
    if grade["strict"]:
        for i in visible:
            group=[k for c in a[i:] for k in questions(c)]
            if (len(group)!=len(a)-i or not 2<=len(group)<=4 or
                    any(len(questions(c))!=1 for c in a[i:]) or
                    {k[0] for k in group}!={"S","D"} or set(group)!=exposed(receipts,i)
                    or len(group)!=len(set(group))):
                continue
            for j,name in enumerate(group,i+1):
                e,=[x for x in receipts if x["call"]==j]
                if e["accepted"]!=[name] or e["conflict"] or e["violations"]:
                    raise ValueError("Invalid source")
            start=a[i]["dispatched_monotonic_seconds"]
            end=a[-1]["return_monotonic_seconds"]
            body=occupancy(lines(sealed(base,"private/flight/flight.jsonl")),start,end)
            return dict(common,status="observed-tail",from_call=i+1,tail=" ".join(group),span=end-start,
                        body=body,upper=end-start-body)
    return dict(common,status="later-release" if grade["strict"] else "failed",
                from_call=None,tail="",span=None,body=None,upper=None)


def inventory():
    rows=[]
    suffix=[]
    for base in sorted(ROOT.glob("row-cross[0-9][0-9]/*")):
        if not (base/"digests.json").is_file():
            continue
        if not (base/"private/robot/model_calls.jsonl").is_file():
            continue
        n=int(base.parent.name[-2:])
        grade=read(sealed(base,"grade.json"))
        a=lines(robot(base,"model_calls.jsonl"))
        if any((r["model"],r["reasoning_effort"])!=("gpt-6.1-terra","medium") for r in a):
            raise ValueError("Changed service")
        shapes=Counter("".join(k[:1] for k in questions(c)) for c in a)
        if set(shapes)-{"S","D","SSSS",""}:
            raise ValueError("Additional combined service observed")
        rows.append(dict(task=n,arm=base.name,strict=grade["strict"],recorded=len(a),
                         ordinary=shapes[""],front=shapes["S"],second=shapes["D"],row=shapes["SSSS"]))
        if base.name=="flexed":
            row=potential(n,base,a,grade)
            if row:
                suffix.append(row)
    return rows,suffix


def earlier():
    # Ordinary control replies may include repeated records. Require two
    # newly evidenced views in a single original call, a matched timestamp,
    # the receiver decision and both final sources. Count failures too.
    for template in ("row-dev[0-9][0-9]/*","row-cross[0-9][0-9]/*"):
        for base in sorted(ROOT.glob(template)):
            if not (base/"digests.json").is_file() or not (base/"private/robot/model_calls.jsonl").is_file():
                continue
            calls=lines(robot(base,"model_calls.jsonl"))
            for j,c in enumerate(calls,1):
                if questions(c):
                    continue
                out=c.get("output")
                records=out.get("records") if isinstance(out,dict) else None
                if not isinstance(records,list):
                    continue
                matches=[]
                for fact in records:
                    if not isinstance(fact,dict):
                        continue
                    token=fact.get("evidence_image_id")
                    if type(token) is not str or not token.startswith("onboard_") or Path(token).name!=token:
                        continue
                    if not (base/"private/robot"/(token+".json")).is_file():
                        continue
                    meta=read(robot(base,token+".json"))
                    if meta["sha256"] not in c.get("image_sha256",()):
                        continue
                    if (meta["received"]>c["dispatched_monotonic_seconds"]
                           or digest(robot(base,token+".jpg"))!=meta["sha256"]):
                        raise ValueError("Missing photo")
                    if meta["key"][:1] in ("S","D"):
                        matches.append((meta["key"],token,fact))
                if {n[:1] for n,_,_ in matches}!={"S","D"}:
                    continue
                receipts=[e for e in lines(robot(base,"scheduler.jsonl"))
                          if e["event"]=="receipt" and e["call"]==j]
                accepted=set(receipts[0]["accepted"]) if receipts else set()
                delivered=read(robot(base,"report.json")) if (base/"private/robot/report.json").exists() else {}
                actual=delivered.get("records",[]) if isinstance(delivered,dict) else []
                kept=sum(any(row.get("evidence_image_id")==v and row.get("facts")==q.get("facts")
                             for row in actual) for k,v,q in matches if k in accepted)
                grade=read(sealed(base,"grade.json"))
                yield dict(task=base.parent.name,arm=base.name,call=j,
                           kinds=" ".join(k for k,_,_ in matches),photos=len(c["image_sha256"]),
                           accepted=sum(k in accepted for k,_,_ in matches),kept=kept,strict=grade["strict"],
                           seconds=c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("output",type=Path)
    dest=p.parse_args().output
    rows,suffix=inventory()
    hits=list(earlier())
    print("Complete records",len(rows),"suffix",len(suffix),"mixed reports",len(hits))
    for name,table in (("INVENTORY",rows),("HISTORY",suffix),("OLDER",hits)):
        save(dest,name,table)
