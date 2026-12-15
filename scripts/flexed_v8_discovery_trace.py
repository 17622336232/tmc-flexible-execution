"""Audit rule-level discovery at already written single survey questions.

This diagnostic never enters a controller. It reconstructs a narrow
opportunity set independently of the planner's candidate function, using
only the contract, measured exposure, and already issued observations.
Membership is not proof of full resource feasibility or actual savings.
"""
from argparse import ArgumentParser
from csv import DictWriter
from pathlib import Path
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_material_report import (
    config,BASE,choices,record,verify_protocol,
    STRUCTURED_GROUPS,TYPED_PROTOCOL,EXECUTED_SHARED,GUARDED_PROTOCOL,
    RECEIPT_GROUPS,RECEIPT_PROTOCOL,FORECAST_GROUPS,FORECAST_PROTOCOL,
    RELEASE_GROUPS,RELEASE_PROTOCOL,TRANSFER_GROUPS,TRANSFER_PROTOCOL)

CASES=((STRUCTURED_GROUPS,TYPED_PROTOCOL,"typed-01"),
       (EXECUTED_SHARED,GUARDED_PROTOCOL,"shared-01"),
       (RECEIPT_GROUPS,RECEIPT_PROTOCOL,"receipt-01"),
       (FORECAST_GROUPS,FORECAST_PROTOCOL,"forecast-01"))


def physical(cfg,data,directory,start):
    """Prior opportunity witness, restricted to a fresh single front photo."""
    items=data.get("question_photos",())
    if len(items)!=1:
        return
    key=items[0]["view"]
    if not key.startswith("S") or data.get("geometry",{}).get("station")!=key:
        return
    image_id=items[0]["image_id"]
    if shown_ids(data)!=[image_id] or data.get("current_image_id")!=image_id:
        return
    frame=read(directory/(image_id+".json"))
    if (frame["key"]!=key or frame["received"]>start or
            digest(directory/(image_id+".jpg"))!=frame["sha256"]):
        raise ValueError("Survey not attached before dispatch")
    visible={r["object_id"]:r["facts"] for r in data.get("records",[])}
    if len(visible)!=len(data.get("records",[])):
        raise ValueError("Duplicate evidence")
    if key in visible:
        return
    return opportunities(cfg,key,visible)


def opportunities(cfg,key,observed):
    """No simulation labels, predicted probabilities, logits or plan order."""
    public=cfg["transfer"]
    if not cfg["execution_scope"]["parallel"]:
        return set()
    both=public.get("mode")=="paired"
    allowed=set()
    if ("D"+key[1:] not in observed and (both or cfg["local_photography"])):
        allowed.add("P")
    fronts={"S%d"%i for i in range(1,cfg["count"]+1)}
    if key not in fronts:
        raise ValueError("Unregistered survey")
    # If the revealed result could still leave a survey to do, another
    # legally approachable station is available. A search may stop early.
    if fronts-{key}-set(observed):
        allowed.add("G")
    # A past local measurement could also have released a different
    # station's detail. A whole-row comparison cannot yet release one.
    gate=public.get("condition",{})
    for k in fronts & set(observed):
        if "D"+k[1:] in observed:
            continue
        if both:
            opened=observed[k]["reading"]["possible"] is True
        else:
            datum=observed[k][public["first"]]
            op=gate["op"]
            limit=gate["value"]
            opened=((op=="eq" and datum==limit) or (op=="lt" and datum<limit) or
                    (op=="gt" and datum>limit))
        if opened:
            allowed.add("G")
    return allowed


def audit(n,version):
    cfg=config(n)
    data=record(n,"flexed",version)
    src=BASE/cfg["id"]/"flexed/private/robot"
    calls=lines(src/"model_calls.jsonl")
    results={}
    for item in choices(n):
        step=item["step"]
        if item["when"]!="pending":
            continue
        job=calls[step-1]
        op=physical(cfg,job["input"],src,job["dispatched_monotonic_seconds"])
        if op is None:
            continue
        if (len(job["image_sha256"])!=1 or job["image_sha256"][0]!=digest(
                src/(job["input"]["current_image_id"]+".jpg"))):
            raise ValueError("Mismatched survey")
        allowed={k[0] for k in item["legal_instrument"].split()}
        joint={k[0] for k in item["joint_feasible"].split()}
        priced={k[0] for k in item["priced"].split()}
        if not priced<=joint<=allowed<=op:
            raise ValueError("Expansion needs a new audit scope")
        row=results.setdefault(("case",step),dict(op=op,g=set(),j=set(),p=set(),hold=False,
                                              move="",used=False,early=False))
        if op!=row["op"] or row["move"]:
            raise ValueError("Intervening action or changed evidence")
        row["g"].update(allowed)
        row["j"].update(joint)
        row["p"].update(priced)
        row["hold"]|=item["decision"]=="W" and item["cause"]=="preserve" and bool(priced)
        if item["dispatched"]:
            row.update(move=item["decision"][0],used=item["strict_use"],
                       early=item["strict_use"] and item["shutter_before_reply"] is True)
    records=list(results.values())
    score=dict(group=n,version=data["version"],passed=data["passed"],delegated=data["delegated"],
               compact=data["offer_compact"],supplied=int(data["provided_stations"]),
               surveys=len(records),no_change=sum(not r["move"] for r in records),
               economic_wait=sum(r["hold"] and not r["move"] for r in records),
               three_comparable=sum(len(r["p"])==2 for r in records))
    for k in "PG":
        for role,metric in zip(("op","g","j","p"),("available","generated","joint","priced")):
            score[k+"_"+metric]=sum(k in r[role] for r in records)
        for metric,selector in (("issued",lambda r:True),("strict_use",lambda r:r["used"]),
                                ("shutter_during_and_used",lambda r:r["early"])):
            score[k+"_"+metric]=sum(r["move"]==k and selector(r) for r in records)
    return score


def local_material(n,version):
    """Distinguish moving, acquired, attached, judged, used, and wasted.

    A local move is counted even if the image was not yet available when
    the earlier verdict arrived. A withheld image retains a local record.
    """
    cfg=config(n)
    record(n,"flexed",version)
    base=BASE/cfg["id"]/"flexed"
    src=base/"private/robot"
    trace=base/"private/flight"
    calls=lines(src/"model_calls.jsonl")
    flight=lines(trace/"flight.jsonl")
    grade=read(base/"grade.json")
    actions=lines(src/"scheduler.jsonl")
    snapshots=[r for r in actions if r["event"]=="advance" and r["selected"].startswith("P")]
    for step in snapshots:
        site=step["site"]
        first=step["step"]
        sent=calls[first-1]
        returned=sent["return_monotonic_seconds"]
        idx=next(i for i,row in enumerate(flight) if row["event"]=="move_start" and row["t"]>=step["t"])
        departure=flight[idx]
        if (departure["key"]!=site or not step["local_write"]<=step["t"]<=departure["t"]<returned):
            raise ValueError("Invalid deployment interval")
        stop=next(i for i in range(idx+1,len(flight)) if flight[i]["event"] in ("move_end","move_failure"))
        if flight[stop]["event"]=="move_failure":
            raise ValueError("Unsupported partial leg")
        ready=flight[stop]["t"]
        obs=next((r for r in flight[stop+1:] if r["event"] in ("camera_end","move_start")),None)
        exposure=obs and obs["event"]=="camera_end"
        attached=[]
        lag=None
        delivered=False
        if exposure:
            if obs["key"]!=site or digest(trace/(obs["name"]+".jpg"))!=obs["sha256"]:
                raise ValueError("Unsigned photo")
            lag=round(obs["t"]-returned,6)
            for i,m in enumerate(calls,1):
                for pic,identity in zip(shown_ids(m["input"]),m["image_sha256"]):
                    if identity==obs["sha256"]:
                        stamp=read(src/(pic+".json"))
                        if stamp["exposure"]==obs["name"]:
                            if stamp["key"]!=site or digest(src/(pic+".jpg"))!=identity:
                                raise ValueError("Unbound attachment")
                            when=m["dispatched_monotonic_seconds"]
                            if when<obs["t"] or cfg["local_photography"] and when<returned:
                                raise ValueError("Image sent without the required receipt")
                            attached.append((i,when,pic))
            delivered=any(item["step"]==first and item["key"]==site for item in grade["adopted"])
            if delivered and not any(a==grade["evidence"][site]["call"] for a,_,_ in attached):
                raise ValueError("Adoption without the original bytes")
        yield dict(group=n,step=first,from_site=step["origin"],towards=site,issued=True,
                   prior_scope="local-only" if cfg["local_photography"] else "both-open",
                   motion_s=round(ready-departure["t"],6),
                   overlap_motion_s=round(min(ready,returned)-departure["t"],6),
                   photo=bool(exposure),photo_minus_verdict_s=lag,
                   attachments=len(attached),first_send_minus_verdict_s=(
                       round(attached[0][1]-returned,6) if attached else None),
                   adopted=delivered,strict=grade["strict"],strict_use=delivered and grade["strict"])


def run(cases):
    for groups,signature,label in cases:
        verify_protocol(groups,signature)
        for n in groups:
            yield audit(n,label)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--table",type=Path)
    p.add_argument("--photos",action="store_true")
    family=p.add_mutually_exclusive_group()
    family.add_argument("--release",action="store_true")
    family.add_argument("--transfer",action="store_true")
    args=p.parse_args()
    path=args.table
    cases=(((RELEASE_GROUPS,RELEASE_PROTOCOL,"release-01"),) if args.release else CASES)
    if args.transfer:
        cases=((TRANSFER_GROUPS,TRANSFER_PROTOCOL,"transfer-02"),)
    rows=list(run(cases))
    if args.photos:
        rows=[r for groups,_,label in cases for n in groups for r in local_material(n,label)]
    if path:
        with path.open("x",newline="") as f:
            w=DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for row in rows:
        print(*row.values())
