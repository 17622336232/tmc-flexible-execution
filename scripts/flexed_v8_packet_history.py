"""Prequential transfer support from authorized released observations, never truth.

A complete ordered series of final singles can provide a conditional
outcome but never a grouped service duration. Include interrupted runs
separately. Only final, real three-image service clocks price that role.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE


def issued(ep,h):
    seal=read(ep/"digests.json")
    def checked(file):
        p=ep/file
        if (digest(p)!=seal[file] or file.endswith(".jsonl") and h["sources"].get(str(p))!=seal[file]):
            raise ValueError("Changed decision input")
        return p
    c=lines(checked("private/robot/model_calls.jsonl"))
    if not c or c[0].get("error"):
        return
    j=lines(checked("private/robot/scheduler.jsonl"))
    receipt={r["call"]:r for r in j if r["event"]=="receipt"}
    work={r["call"]:r for r in j if r["event"]=="work-update"}
    sites=["S"+str(i) for i in range(1,7)]
    prefix=sites[:3]
    tail=sites[3:]
    seen={}
    state=None
    for i,q in enumerate(c,1):
        after=receipt.get(i,{})
        output=q.get("output") or {}
        error=(q.get("error") or {}).get("code")
        if state and error:
            return dict(state,status=error)
        if error:
            return
        if not after or after["violations"] or after["conflict"] or after["offer"]!=sites:
            if state:
                return dict(state,status="restore")
            return
        for row in output.get("records") or []:
            k=row.get("object_id")
            truth_value=(row.get("facts") or {}).get("cracked")
            if k in after["accepted"] and type(truth_value) is bool:
                name=row["evidence_image_id"]
                if name not in after["source_ids"] or "/" in name or not name.startswith("onboard_"):
                    raise ValueError("Unattached answer")
                meta=read(checked("private/robot/"+name+".json"))
                if (meta["key"]!=k or meta["sha256"] not in q["image_sha256"]
                        or digest(checked("private/robot/"+name+".jpg"))!=meta["sha256"]
                        or meta["received"]>q["dispatched_monotonic_seconds"]):
                    raise ValueError("Unissued exposure")
                seen[k]=truth_value
        if not state and set(seen)==set(prefix):
            paid=[k for k in after["remaining"] if k.startswith("D")]
            target=next(("D"+k[1:] for k in reversed(prefix) if "D"+k[1:] in paid),None)
            if (not target or not work.get(i,{}).get("on_owed")
                    or [k for k in after["remaining"] if k.startswith("S")]!=tail
                    or any(seen.get("S"+k[1:]) is not True for k in paid)):
                return
            state=dict(group=ep.parent.name,known=sum(seen.values()),outstanding=len(paid),
                issued=i,target=target,mode="other",pressed=bool((output.get("action") or {}).get("goal")==target))
            continue
        if not state:
            continue
        if i==state["issued"]+1:
            subjects=[v["station"] for v in q["input"].get("pending_surveys",())]
            state["mode"]="triple" if subjects==tail else "sequence"
        if not work.get(i,{}).get("on_owed") or output.get("report"):
            return dict(state,status="restore")
        if set(seen)==set(sites):
            action=output.get("action") or {}
            consistent=(not any(seen[k] for k in tail) and action.get("type")=="move"
                and action.get("goal")==state["target"] and action.get("immediate",False) is False
                and state["target"] in after["remaining"])
            return dict(state,status="use" if consistent else "restore",later_positive=any(seen[k] for k in tail))
        if any(k.startswith("D") for k in after["accepted"]) or state["mode"]=="triple":
            return dict(state,status="restore")
    if state:
        return dict(state,status="restore")


def extend(file,through):
    h=read(file)
    if "open_packets" in h:
        raise ValueError("Cannot append twice")
    rows=[]
    for i in range(6,through+1):
        root=BASE/("row-dev%02d"%i)
        reg=root/"registration.json"
        cfg=read(reg)["config"]
        if (cfg["study"]!="development" or cfg.get("calibration_cracks") is not None
                or cfg["id"]!=root.name or cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"
                or not cfg["policy"].get("reconsider_owed")):
            raise ValueError("Not an ordinary delegated work scope")
        if cfg["count"]!=6:
            continue
        for k in cfg["order"]:
            if k in ("original","common","srdrone","typefly"):
                continue
            ep=root/k
            if read(ep/"start.json")["registration"]!=digest(reg):
                raise ValueError("Mismatched cohort")
            r=issued(ep,h)
            if r:
                rows.append(r)
    h["open_packets"]=rows
    h["sources"][str(file)]=digest(file)
    return h


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--through",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    h=extend(a.prior,a.through)
    write(a.out,h)
    print(Counter((r["known"],r["outstanding"],r["status"],r["mode"]) for r in h["open_packets"]))
    print(sorted({(r["group"],r["known"],r["status"]) for r in h["open_packets"]}))
