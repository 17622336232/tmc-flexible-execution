"""Count opportunities independent of the actual decision to fly again."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_packet_replay import verified,exposures
from scripts.flexed_v8_diagnostics import write


def opportunities(ep):
    check=verified(ep)
    robot="private/robot/"
    if not (ep/robot/"scheduler.jsonl").is_file():return []
    j=lines(check(robot+"scheduler.jsonl"))
    calls=lines(check(robot+"model_calls.jsonl"))
    receipts={r["call"]:r for r in j if r["event"]=="receipt"}
    work={r["call"]:r for r in j if r["event"]=="work-update"}
    earlier=set()
    out=[]
    for i,q in enumerate(calls,1):
        d=q["input"]
        if not d.get("current_image_id") or "geometry" not in d or not q.get("dispatched_monotonic_seconds"):continue
        frames=exposures(check,q)
        at=d["geometry"].get("station","")
        known=receipts.get(i-1,{})
        allowed=known.get("remaining",[])
        if at.startswith("D") and at in allowed and not any(d.get(k) for k in ("pending_details","pending_surveys","pending_recheck")):
            now=frames[d["current_image_id"]]
            for pic,v in frames.items():
                k=v["key"]
                if (not k.startswith("D") or k==at or k not in allowed or v["exposure"] in earlier or v["received"]>=now["camera_begin"]):continue
                if not any(z<i and r["t"]<=v["camera_begin"] and "S"+k[1:] in r["accepted"] and
                    any(v.get("object_id")=="S"+k[1:] and v.get("facts",{}).get("cracked") is True
                    for v in (calls[z-1].get("output") or {}).get("records",[]))
                    for z,r in receipts.items()):
                    raise ValueError("Old exposure lacked a receipt")
                grant=work.get(i-1,{})
                yes=all(grant.get(a,False) for a in ("on_owed","on_order","on_pair")) and (
                    len(allowed)>1 and len(frames)<=4 and all(a.startswith("D") for a in allowed)
                    and not known.get("conflict") and not known.get("violations") and v["epoch"]==now["epoch"]
                    and d.get("scene_conditions",{}).get("dynamic") is False)
                answered=k in receipts.get(i,{}).get("accepted",[]) and any(x.get("evidence_image_id")==pic and x.get("object_id")=="S"+k[1:] and "asset_id" in x.get("facts",{}) for x in (q.get("output") or {}).get("records",[]))
                out.append(dict(group=ep.parent.name,arm=ep.name,seal=digest(ep/"digests.json"),call=i,site=k,at=at,count=len(allowed),grant=yes,
                    answer=answered,advanced=any(e["event"]=="advance" and e["step"]==i and e["site"]==k for e in j)))
        earlier.update(x["exposure"] for x in frames.values())
    return out


def existing():
    hits=[]
    for g in ["row-dev%02d"%n for n in range(1,21)]+["row-pressure%02d"%n for n in range(1,6)]:
        d=BASE/g
        for arm in read(d/"registration.json")["config"]["order"]:
            if not (d/arm/"digests.json").is_file():
                if d.name!="row-dev01" or (d/arm).exists():raise ValueError("Missing archive")
                continue
            hits.extend(opportunities(d/arm))
    return hits


if __name__=="__main__":
    arg=ArgumentParser()
    arg.add_argument("--out",type=Path,required=True)
    args=arg.parse_args()
    hits=existing()
    write(args.out,dict(source=digest(Path(__file__)),hits=hits,
        scope="First appearance of an outstanding released older ID alongside another current ID with no "
              "explicit combined request. Excludes explicit, recheck, already answered or previously shown "
              "images. Condition on available consent separately. Descriptive only."))
    print(Counter((x["grant"],x["advanced"],x["answer"]) for x in hits))
