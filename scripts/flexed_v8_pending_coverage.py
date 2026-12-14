"""Audit advances to poses already attached to an ordinary GPT request.

Exposure support and prior approval are checked before inspecting the answer.
Later use and time decompositions are entirely post hoc.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_mobile_clocks import model,transfer
from scripts.flexed_v8_packet_replay import verified,exposures


def roles_match(ep,record):
    if record.get("reason"):
        return {}
    calls=lines(verified(ep)("private/robot/model_calls.jsonl"))
    groups={}
    for i,role in record["roles"].items():
        if not role:
            continue
        r=calls[i-1]
        data=r["input"]
        groups[role]=(r["instructions_sha256"],len(r["image_sha256"]),
                      data["geometry"]["station"],(r["output"].get("action") or {}).get("type"),
                      bool(r["output"].get("report")))
    return groups


def matched_times(a,b,aa,bb):
    """Only align the same field set, prompt, camera count and action type.

    This does not equate user states, preceding context or picture bytes.
    Unmatched packets keep their own observed durations.
    """
    if a.get("reason") or b.get("reason"):
        return dict(why="uncompleted")
    if [x[2:] for x in a["action"]]!=[x[2:] for x in b["action"]]:
        return dict(why="action-order")
    shared=sorted(k for k in aa.keys() & bb.keys() if aa[k]==bb[k])
    out=[]
    for n in range(1,len(shared)+1):
        for subset in combinations(shared,n):
            for donor in (a,b):
                prices={k:donor["durations"][k] for k in subset}
                x,y=[transfer(u,{**u["durations"],**prices}) for u in (a,b)]
                out.append(dict(aligned=list(subset),donor=donor["name"],
                      first=x["seconds"],second=y["seconds"],gap=y["seconds"]-x["seconds"],
                      capped=x["capped"] or y["capped"]))
    return dict(why="same-movements",roles=shared,cases=out)


def scan(ep):
    check=verified(ep)
    where="private/robot/"
    f=ep/where/"scheduler.jsonl"
    if not f.exists():
        if where+"scheduler.jsonl" in read(ep/"digests.json"):
            raise ValueError("Missing scheduler log")
        return Counter(),[]
    events=lines(check(where+"scheduler.jsonl"))
    moves=[x for x in events if x["event"]=="advance"]
    summary=Counter()
    if not moves:
        return summary,[]
    q=lines(check(where+"model_calls.jsonl"))
    flight=lines(check("private/flight/flight.jsonl"))
    receipts={r["call"]:r for r in events if r["event"]=="receipt"}
    positions=[]
    for move in moves:
        i=move["step"]
        k=move["site"]
        summary[k[0]]+=1
        ask=q[i-1]
        shown=exposures(check,ask)
        ids=[name for name,frame in shown.items() if frame["key"]==k]
        if not ids:
            continue
        if (move["origin"]!=ask["input"]["geometry"]["station"] or
                not ask["dispatched_monotonic_seconds"]<=move["t"] or
                any(shown[p]["epoch"]!=flight[0]["epoch"] for p in ids)):
            raise ValueError("Not the same exposure state")
        allowed=True
        if k.startswith("D"):
            allowed=all(any(j<i and "S"+k[1:] in r["accepted"] and r["t"]<=shown[name]["camera_begin"]
                            and any(row.get("object_id")=="S"+k[1:] and row.get("facts",{}).get("cracked") is True
                                for row in q[j-1]["output"].get("records",[]))
                            for j,r in receipts.items()) for name in ids)
            if not allowed:
                raise ValueError("Missing prior positive receipt")
        summary[k[0]+"_shown"]+=1
        # Only here inspect the reply, actual advance and delivered evidence.
        end=receipts.get(i,{})
        g=read(check("grade.json"))
        cited=g["evidence"].get(k,{})
        next_step=next((r["dispatched_monotonic_seconds"] for r in q[i:]),float("inf"))
        taken=[z["name"] for z in flight if z["event"]=="camera_end" and z["key"]==k
               and move["t"]<=z["t"]<next_step]
        fields=[r["evidence_image_id"] for r in (ask.get("output") or {}).get("records",())
                 if r.get("evidence_image_id") in ids]
        positions.append(dict(group=ep.parent.name,method=ep.name,call=i,at=move["origin"],target=k,
             attached=ids,previous_exposures=[shown[name]["exposure"] for name in ids],allowed=allowed,
             later_exposures=taken,remaining_before=receipts[i-1]["remaining"],
             judged=k in end.get("accepted",()) and bool(fields),cited=cited,
             remaining=end.get("remaining"),complete=g["strict"],digest=digest(ep/"digests.json")))
    return summary,positions


def review(labels):
    amounts=Counter()
    seen=[]
    clocks=[]
    for name in labels:
        root=BASE/name
        register=root/"registration.json"
        cfg=read(register)["config"]
        models=[]
        if cfg["study"]!="development" or cfg["id"]!=name:
            raise ValueError("No formal data")
        for arm in cfg["order"]:
            ep=root/arm
            if not ep.exists() and name.startswith("row-dev"):
                continue
            if (not (ep/"digests.json").is_file() or
                    read(verified(ep)("start.json"))["registration"]!=digest(register)):
                raise ValueError("Unsealed or mismatched")
            if arm in ("typefly","srdrone"):
                continue
            n,rows=scan(ep)
            seen.extend(rows)
            amounts.update(n)
            if cfg["policy"].get("many_order"):
                trace=model(ep,cfg)
                models.append((trace,roles_match(ep,trace)))
        for (a,ak),(b,bk) in combinations(models,2):
            clocks.append(dict(group=name,first=a["name"],second=b["name"],**matched_times(a,b,ak,bk)))
    return dict(counts=dict(amounts),matches=seen,clocks=clocks,groups=labels,source=digest(Path(__file__)),
         scope="Only motions marked advance in ordinary GPT controller arms. A recent image is not an answer. "
               "Role-alignment is a fixed-trace clock sensitivity only.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--ordinary",required=True,type=int)
    p.add_argument("--pressure",required=True,type=int)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    labels=[f"{kind}{i:02}" for kind,count in (("row-dev",args.ordinary),
              ("row-pressure",args.pressure)) for i in range(1,count+1)]
    data=review(labels)
    write(args.out,data)
    print(data["counts"])
    for x in data["matches"]:
        print(x["group"],x["method"],x["call"],x["target"],x["judged"],x["complete"])
