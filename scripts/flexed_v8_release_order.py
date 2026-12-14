"""Prequential audit of released work orders. No simulator labels or grader.

When the last survey receipt leaves two IDs, evaluate one hypothetical
order delegation. Only preceding layouts supply flight costs. The signed
source records predate this separate permission, so grants are never
credited as actual interventions or as observed task-time savings.
"""
from argparse import ArgumentParser
from collections import defaultdict,Counter
import json
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.intent import Intention
from research.flexed_v8.mobile import State,Ledger,distance
from research.flexed_v8.released_order import choose
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE


def events(p):
    with p.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def legs(f,group,limit=None):
    """Count every completed multi-leg return once. Retain failed attempts."""
    seen=[]
    origin=site="H"
    flight=segment=0.
    started=None
    def add(a,b,t,ok):
        if a!=b and a[0] in "SD" and b[0] in "SDH":
            seen.append((group,a,b,t,ok))
    for e in events(f):
        if limit is not None and e["t"]>limit:
            break
        kind=e["event"]
        if kind=="move_start":
            if started is not None:
                raise ValueError("Overlapping movement")
            started=e
        if kind not in ("move_end","move_failure"):
            continue
        if not started or e["key"]!=started["key"] or e["t"]<=started["t"]:
            raise ValueError("Unbound leg")
        t=e["t"]-started["t"]
        key=e["key"]
        flight+=t
        segment+=t
        started=None
        end=key[4:] if key.startswith("via-") else "H" if key.startswith("home-leg-") else key
        if kind=="move_failure":
            add(origin,end,segment,False)
            if origin!=site:
                add(site,end,t,False)
            break
        if key.startswith("home-leg-"):
            site=None
            continue
        if site and (key!=end or site!=origin) and end!="H":
            add(site,end,t,True)
        site=end
        if key==end:
            add(origin,end,segment,True)
            origin=end
            segment=0.
    return seen,flight


def profile(samples):
    edges=defaultdict(list)
    for g,a,b,t,ok in samples:
        edges[a+">"+b].append((g,t,ok))
    result={}
    for tag,visits in edges.items():
        good=[t for _,t,ok in visits if ok]
        result[tag]=dict(groups=len({g for g,_,ok in visits if ok}),n=len(good),
            min=min(good) if good else None,max=max(good) if good else None,failed=len(visits)-len(good))
    return result


def prefix(ep,cfg,history):
    """Reconstruct obligations using receipts, shown poses and exposure hashes."""
    seal=read(ep/"digests.json")
    files=ep/"private/robot"
    def checked(p):
        if seal.get(str(p.relative_to(ep)))!=digest(p):
            raise ValueError("Input seal changed")
        return p
    journal=files/"scheduler.jsonl"
    if not journal.exists():
        return
    calls=events(checked(files/"model_calls.jsonl"))
    f=checked(ep/"private/flight/flight.jsonl")
    start=next(events(f))
    goals=start["goals"]
    ledger=Ledger([k for k in goals if k.startswith("S")],start["epoch"])
    previous=Intention()
    for r in events(checked(journal)):
        if r["event"]!="receipt":
            continue
        q=next(calls)
        if r["t"]<q["return_monotonic_seconds"]:
            raise ValueError("Receipt before response")
        reply=q["output"]
        shown={}
        for src in r["source_ids"]:
            if not src.startswith("onboard_") or not src[8:].isalnum():
                raise ValueError("Untrusted image name")
            frame=read(checked(files/(src+".json")))
            if (frame["received"]>q["dispatched_monotonic_seconds"]
                    or frame["sha256"] not in q["image_sha256"]
                    or digest(checked(files/(src+".jpg")))!=frame["sha256"]):
                raise ValueError("Unauthenticated exposure")
            shown[src]=frame
        accepted=ledger.accept(reply,shown,r["t"])
        current=previous.update(ledger.sites,reply,ledger.facts,ledger.conflict)
        owed=r["remaining"]
        station=q["input"].get("geometry",{}).get("station","")
        if (station.startswith("S") and len(owed)==2 and all(k.startswith("D") for k in owed)
                and not r["violations"] and not r["conflict"]):
            if (set(owed)!={v.name for v in ledger.outstanding} or ledger.conflict or ledger.violations
                    or not all(ledger.permits(k) for k in owed) or set(accepted)!=set(r["accepted"])):
                raise ValueError("Release does not follow from this prefix")
            actual=reply.get("action") or {}
            key=actual.get("goal")
            nearest=min(owed,key=lambda k:distance(goals[station],goals[k]))
            proposal=key if actual.get("type")=="move" and key in owed else None
            cases=dict(group=ep.parent.name,arm=ep.name,cut=r["call"],at=station,due=owed,
                     nearest=nearest,suggested=proposal,actual_type=actual.get("type"),
                     prior_defer=previous.on_owed and current.on_owed,
                     already_authorized=previous.on_order and current.on_order,
                     explicit=bool(actual.get("immediate") or reply.get("report")),
                     evidence={k:ledger.rows["S"+k[1:]]["evidence_image_id"] for k in owed})
            if proposal and station in accepted and not cases["explicit"]:
                _,body=legs(f,ep.parent.name,r["t"])
                s=State(tuple(ledger.sites),ledger.facts,station,0.,start["until"]-r["t"],
                    cfg["per_arm"]-r["call"],0,cfg["motion_budget"]-body)
                options=cfg["policy"]
                cases["if_granted"]={m:choose(s,proposal,goals,history,options,m)
                                       for m in ("flexed","without-history")}
                cases["if_granted"]["sparse"]=choose(s,proposal,goals,history,
                        dict(options,sparse_return_stress=True),"flexed")
            return cases
        previous=current


def audit(source,until):
    prior=read(source)
    records=defaultdict(list)
    outcome=[]
    files={}
    for i in range(1,until+1):
        name="row-dev%02d"%i
        reg=BASE/name/"registration.json"
        cfg=read(reg)["config"]
        if (cfg["id"]!=name or cfg["study"]!="development" or cfg["model"]!="gpt-6.1-terra"
                or cfg["effort"]!="medium" or cfg.get("calibration_cracks") is not None):
            raise ValueError("Unexpected cohort")
        n=str(cfg["count"])
        panel=dict(release_routes={n:profile(records[n])})
        for k in cfg["order"]:
            ep=reg.parent/k
            if not ep.exists():
                continue
            if not (ep/"digests.json").exists() or read(ep/"start.json")["registration"]!=digest(reg):
                raise ValueError("Unsealed source")
            f=ep/"private/flight/flight.jsonl"
            if not f.is_file() and not (ep/"private/robot/scheduler.jsonl").is_file():
                continue
            if digest(f)!=prior["sources"].get(str(f)):
                raise ValueError("Missing flight in history "+str(f))
            files[str(f)]=digest(f)
            # This controller has a decision loop with receipt-logged release.
            if k not in ("srdrone","typefly"):
                row=prefix(ep,cfg,panel)
                if row:
                    outcome.append(row)
        # No same-layout transfer, even from an earlier arm.
        for k in cfg["order"]:
            f=reg.parent/k/"private/flight/flight.jsonl"
            if str(f) in files:
                records[n].extend(legs(f,name)[0])
    extended=dict(prior,release_routes={n:profile(x) for n,x in records.items()})
    extended["sources"][str(source)]=digest(source)
    return extended,dict(source=digest(source),code=digest(Path(__file__)),legs=files,cuts=outcome,
        scope="Post-receipt opportunity audit. No historical order consent inferred. No online outcomes.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--through",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--audit",type=Path,required=True)
    a=p.parse_args()
    history,review=audit(a.prior,a.through)
    rows=review["cuts"]
    print(len(rows),Counter(r["actual_type"] for r in rows),
          Counter(r["if_granted"]["flexed"]["why"] for r in rows if "if_granted" in r))
    for r in rows:
        if r["suggested"] and r["suggested"]!=r["nearest"]:
            print(r)
    write(a.audit,review)
    write(a.out,history)
