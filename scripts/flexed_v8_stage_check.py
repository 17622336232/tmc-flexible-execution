"""Two-clock sensitivity for a five-front proposal, before and after S1.

Reads only prior six-front receipts for timing, never a new scene's answers.
The pressure split changes the outage sensitivity, not the ordinary prior.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import median

from research.flexed_v8.frontier_batches import forecast,propose
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import Costs,State
from research.flexed_v8.packet_risk import validated,counts,stress
from research.flexed_v8.referee import read,lines
from research.flexed_v8.role_timing import robust,indices
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_mobile_prior import include_returned_packets,settled_turn
from scripts.flexed_v8_packet_replay import verified,exposures
from scripts.flexed_v8_report import check_attempts
from scripts.flexed_v8_role_history import traces
from scripts.flexed_v8_row import stops

ORDINARY=["row-dev%02d"%i for i in range(1,21)]
PRESSURE=["row-pressure%02d"%i for i in range(1,9)]
ORDER=tuple("S%d"%i for i in range(1,6))


def singles(h):
    items=[]
    for name in ORDINARY[5:]:
        folder=BASE/name
        cfg=read(folder/"registration.json")["config"]
        for arm in cfg["order"]:
            if arm in ("original","common","typefly","srdrone"):
                continue
            ep=folder/arm
            history=traces(ep,cfg["count"],h)
            if history["status"]!="single":
                continue
            check=verified(ep)
            qs=lines(check("private/robot/model_calls.jsonl"))
            first,other=qs[1:3]
            got=exposures(check,other)[other["input"]["current_image_id"]]
            if got["key"]!="S2" or got["camera_begin"]<first["dispatched_monotonic_seconds"]:
                raise ValueError("Unexpected second exposure")
            items.append(dict(history,at_first=got["received"]<first["return_monotonic_seconds"]))
    if ([{k:v for k,v in x.items() if k!="at_first"} for x in items]!=
            [v for v in h["ordered_fronts"] if v["status"]=="single"]):
        raise ValueError("Incomplete ordered service history")
    return items


def historical(h):
    """Keep the enhanced workers that were omitted by the older method list."""
    comparison=deepcopy(h)
    include_returned_packets(comparison,PRESSURE)
    pairs=[]
    seals={}
    for name in ORDINARY+PRESSURE:
        folder=BASE/name
        reg=folder/"registration.json"
        cfg=read(reg)["config"]
        for arm in cfg["order"]:
            ep=folder/arm
            if not ep.exists() or arm in ("original","typefly","srdrone"):
                continue
            check=verified(ep)
            if read(check("start.json"))["registration"]!=digest(reg):
                raise ValueError("Registration mismatch")
            seals[name+"/"+arm]=digest(ep/"digests.json")
            calls=lines(check("private/robot/model_calls.jsonl"))
            check_attempts(lines(check("private/robot/sends.jsonl")),calls,cfg["per_arm"])
            if len(calls)<=1:
                continue
            logs=lines(check("private/robot/scheduler.jsonl"))
            receipts={v["call"]:v for v in logs if v["event"]=="receipt"}
            seen=set()
            for j,q in enumerate(calls):
                data=q["input"]
                items=data.get("pending_surveys") or []
                code=(q.get("error") or {}).get("code")
                duration=q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"]
                if len(items)==2:
                    x,y=[v["station"] for v in items]
                    photo=exposures(check,q)
                    if (y!="S"+str(int(x[1:])+1) or len(q["image_sha256"])!=3
                            or any(photo[v["image_id"]]["key"]!=v["station"] for v in items)
                            or not code and not {x,y}<=set(receipts[j+1]["accepted"])):
                        raise ValueError("Unverified pair")
                    stage="start" if x=="S1" else "end" if y=="S"+str(cfg["count"]) else "middle"
                    pairs.append(dict(source=name,trial=arm,stage=stage,clock=duration,code=code))
                if name not in PRESSURE or not j or items or data.get("pending_recheck") or data.get("pending_details"):
                    continue
                k=data["geometry"]["station"]
                if k in seen or not k.startswith("S"):
                    continue
                seen.add(k)
                if settled_turn(data,calls[j-1],receipts.get(j)):
                    continue
                pic=data["current_image_id"]
                if exposures(check,q)[pic]["key"]!=k:
                    raise ValueError("Inconsistent source")
                answer=[r.get("facts",{}).get("cracked") for r in (q.get("output") or {}).get("records",[])
                        if r.get("object_id")==k and r.get("evidence_image_id")==pic]
                if not code and (len(answer)!=1 or type(answer[0]) is not bool or k not in receipts[j+1]["accepted"]):
                    raise ValueError("Unsupported response")
                comparison["mobile"].append(dict(block=name+"/"+arm,role="S",n=len(q["image_sha256"]),
                    duration=duration,status=code or "complete",outcome=None if code else answer[0]))
    paid=[(v["group"],v["duration"]) for v in comparison["adjacent_surveys"]
          if v.get("source_kind")=="returned-packet"]
    if Counter(paid)!=Counter((v["source"],v["clock"]) for v in pairs):
        raise ValueError("Lost paired requests")
    return pairs,comparison,seals


def sensitivity(c,opt,rows,w,first,last,pooled,outage):
    """Price from the current camera. Never reuse the past S1 waiting credit."""
    n=sum(w)
    if w not in ((1,2,2),(2,2)) or not rows:
        raise ValueError("Unsupported phase")
    shot=median(c.shots)
    path=ORDER[-n:]
    legs=[c.travel(a,b)+shot for a,b in zip(path,path[1:])]
    fees=opt["compute_ms"]/1000.*(n+len(w))
    field={k:defaultdict(list) for k in ("path","pooled")}
    for r in rows:
        for k in field:
            gains=[]
            for sub in indices(5,6):
                t=[r["duration"][i] for i in sub[-n:]]
                base=sum(max(x,y) for x,y in zip(t,legs+[0.]))
                credit=r["credit"] if k=="path" else pooled
                def service(i,size):
                    if size==1:
                        return t[sum(w[:i])]
                    return last if i==len(w)-1 else first
                target=forecast(w,legs,[shot]*n,service)["seconds"]
                gains.append(base-min(credit,t[-1])-target)
            field[k][r["group"]].append(min(gains))
    quotes={k:robust(v)*(1-outage)-fees for k,v in field.items()}
    return dict(widths=w,from_site=path[0],support=len(rows),groups=len(field["path"]),fees=fees,
                shared_s=min(quotes.values()),conditions=quotes)


def evaluate():
    config=Path("config/flexed_v8_mobile_21.json")
    cfg=read(config)
    opt=cfg["policy"]
    f=Path(cfg["history"])
    h=read(f)
    if any(digest(Path(k))!=v for k,v in h["sources"].items()):
        raise ValueError("Different timing sources")
    pairs,all_rows,seals=historical(h)
    subset=singles(h)
    stats={}
    for k,source in (("ordinary",h),("with_pressure",all_rows)):
        clocks,by=validated(source,4)
        raw=counts(by)
        stats[k]=dict(n=raw[0][1],loss=raw[0][2],stress=stress([1,2,2],raw))
    home=lines(BASE/"row-dev20/flexed/private/flight/flight.jsonl")[0]["goals"]["H"]
    c=Costs(dict(stops(5),H=home),dict(h,leg_span=opt["leg_span"]))
    s=State(ORDER,{},"S1",0.,709.,13,3,234.,verified_finish=True)
    initial=propose(s,c,opt,"flexed",True)
    item,=[x for x in initial["estimates"] if x["widths"]==[1,2,2]]
    if not item["opening_already_available"]:
        raise ValueError("Reference missing its first flight credit")
    high=item["worst_clock_s"][2]
    terminal=max(v["clock"] for v in pairs if not v["code"] and v["stage"]=="end" and v["source"] in ORDINARY)
    good=[x for x in subset if x["at_first"]]
    out={}
    for key,w,eligible in (("initial",(1,2,2),subset),("after",(2,2),subset),("arrived",(2,2),good)):
        out[key]=[sensitivity(c,opt,eligible,w,high,x,item["terminal_credit_s"],item["shared_interruption"])
                  for x in (high,terminal)]
    if abs(item["shared_s"]-out["initial"][0]["shared_s"])>1.e-7:
        raise ValueError("Original price not reproduced")
    gap=out["initial"][1]["shared_s"]-opt["margin"]
    return dict(history=digest(f),config=digest(config),source=digest(Path(__file__)),sends=0,
              limits="Sensitivity with unchanged route to H, no actual permission or new grade. "
              "Pressure history contributes to risk sensitivity only, not the initial price.",
              paired=pairs,clocks=[high,terminal],stats=stats,archives=seals,estimates=out,
              margin=opt["margin"],risk_to_erase=max(0.,gap)/s.remaining)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    arg=p.parse_args()
    result=evaluate()
    write(arg.out,result)
    print(result["clocks"],result["risk_to_erase"])
    for k,entry in result["stats"].items():
        print(k,entry["n"],entry["loss"],entry["stress"]["maximum"])
    for k,v in result["estimates"].items():
        print(k,v[0]["support"],v[0]["groups"],[item["shared_s"] for item in v])
