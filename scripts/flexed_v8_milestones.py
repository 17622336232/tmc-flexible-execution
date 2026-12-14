"""Read-only, independent post-seal milestones. This code is not a controller.

Retain the existing final grade. Separately count valid *received* fields
even when there is no report, after binding them to the request and release.
No scorer values or labels appear in a decision or history file.
"""
from argparse import ArgumentParser
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import lines,read
from research.flexed_v8.mobile_referee import single_record,close
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data


def reached(expected,seen):
    """All distinct required observations and their first valid return."""
    return max((seen[k] for k in expected),default=None) if expected and set(expected)<=set(seen) else None


def stages(ep):
    if not (ep/"digests.json").is_file():
        raise ValueError("Missing final seal")
    cfg=read(ep.parent/"registration.json")["config"]
    row=audit(ep,cfg)
    seal=read(ep/"digests.json")
    if not all(k in seal for k in ("simulation/private/truth.json","masks.json","result.json",
            "private/flight/flight.jsonl","private/robot/model_calls.jsonl","grade.json")):
        raise ValueError("Missing sealed evidence")
    n=cfg["count"]
    start=read(ep/"result.json")["started"]
    roles={}
    for i,v in enumerate(read(ep/"simulation/private/truth.json")["devices"],1):
        roles["S"+str(i)]=v["cracked"]
        if v["cracked"]:
            roles["D"+str(i)]=v["identity"]
    sites={k for k in roles if k.startswith("S")}
    if n!=len(sites) or row["required"]!=len(roles):
        raise ValueError("Different assignment")
    masks=read(ep/"masks.json")
    marks={}
    flight=lines(ep/"private/flight/flight.jsonl")
    goals=flight[0]["goals"]
    cameras={v["name"]:v for v in flight if v["event"]=="camera_end"}
    jobs,body,_=clock_data(ep)
    arrival=next((z-start for a,z,k,p in reversed(body) if k=="move" and p=="H"),None) if row["returned"] else None
    depart=next((a for a,z,k,p in body if k=="move" and (p=="H" or p.startswith("home-leg-"))),float("inf"))
    calls=lines(ep/"private/robot/model_calls.jsonl")
    slots={}
    for i,c in enumerate(calls,1):
        data=c["input"]
        issued=c["dispatched_monotonic_seconds"]
        got=c["return_monotonic_seconds"]
        names=[x["image_id"] for x in data.get("recent_images",[])]
        if data.get("current_image_id"):
            names.append(data["current_image_id"])
        if len(names)!=len(set(names)) or len(names)!=len(c["image_sha256"]):
            raise ValueError("Uncertain attachment order")
        shown=dict(zip(names,c["image_sha256"]))
        answer=c.get("output") or {}
        fields=[]
        for block in (answer,answer.get("report") or {}):
            for item in block.get("records",[]) or []:
                rec=single_record(item,sites)
                if not rec or rec[0] not in roles or rec[2] not in shown or got>depart:
                    continue
                key,value,pic=rec
                if key in marks or type(value)!=type(roles[key]) or value!=roles[key]:
                    continue
                src="private/robot/"+pic
                if src+".json" not in seal or src+".jpg" not in seal:
                    raise ValueError("Unsealed attachment")
                meta=read(ep/(src+".json"))
                frame=masks[pic]
                raw=cameras[meta["exposure"]]
                if (not frame["valid"] or frame["site"]!=key or meta["key"]!=key or raw["key"]!=key
                        or meta["image_id"]!=pic or not close(meta,goals[key]) or raw["t"]>issued
                        or len({seal[src+".jpg"],meta["sha256"],frame["sha256"],raw["sha256"],shown[pic]})!=1):
                    continue
                if key.startswith("D") and meta["camera_begin"]-start<marks.get("S"+key[1:],float("inf")):
                    continue
                fields.append(key)
                marks[key]=got-start
        slots[i]=sorted(fields)
    ready=reached(roles,marks)
    if row["passed"] and (ready is None or arrival is None or not ready<arrival<=row["elapsed_s"]+.002):
        raise ValueError("The independent stage clocks contradict the verdict")
    return dict(group=cfg["id"],method=ep.name,seal=digest(ep/"digests.json"),needed=len(roles),valid=len(marks),
                first_valid=marks,new_fields=slots,front_complete_s=reached(sites,marks),all_evidence_s=ready,
                home_s=arrival,submission_s=row["elapsed_s"] if row["passed"] else None,
                delivered=row["delivered"],sent=row["dispatched"],stop_s=row["elapsed_s"],passed=row["passed"],
                lower_bound_only=not row["passed"],failure=row["errors"])


def study(group):
    root=BASE/group
    cfg=read(root/"registration.json")["config"]
    if cfg["id"]!=group:
        raise ValueError("Registration mismatch")
    rows=[stages(root/m) for m in cfg["order"]]
    return dict(source=digest(Path(__file__)),registration=digest(root/"registration.json"),rows=rows,
        scope="Independent milestones before home, home and accepted final report. Stop time never substitutes "
              "for completion. No additional observations are generated after a failed prefix.")


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("group")
    ap.add_argument("--out",type=Path,required=True)
    opt=ap.parse_args()
    data=study(opt.group)
    write(opt.out,data)
    for v in data["rows"]:
        print(v["method"],v["valid"],v["all_evidence_s"],v["home_s"],v["submission_s"])
