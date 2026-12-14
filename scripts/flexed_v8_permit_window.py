"""Falsify the time value of one tentative visit, with no new requests.

Old tasks prohibited this move. A separate, more permissive task is priced
on unchanged downstream requests. The computation cannot change old grades.
"""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from research.flexed_v8.temporary_capture import Prefix,After,price,choose,MODES
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_packet_replay import verified,exposures
from scripts.flexed_v8_diagnostics import write

EXCLUDE=("original","common","srdrone","typefly")


def anchors():
    p=BASE/"row-cal08/simulation"
    trial=read(p/"probe.json")
    file=p/"private/robot/flight.jsonl"
    actions=lines(file)
    if not trial["complete"] or trial["sends"]:
        raise ValueError("Need original movement-only evidence")
    at=None
    legs={}
    shutters=[]
    for start,end in zip(actions,actions[1:]):
        if start["event"] not in ("camera_start","move_start"):
            continue
        k=start["key"]
        t=end["t"]-start["t"]
        if (k!=end["key"] or end["event"]!=start["event"].replace("_start","_end")
                or not 0<t<25):
            raise ValueError("Calibration incomplete")
        if end["event"]=="move_end":
            legs.setdefault((at,k),[]).append(t)
            at=k
        elif k=="D6":
            if at!=k or digest(file.parent/(end["name"]+".jpg"))!=end["sha256"]:
                raise ValueError("Unbound calibration")
            shutters.append(t)
    return dict(flight=digest(file),probe=digest(p/"probe.json"),
        out=max(legs["S6","D6"]),back=max(legs["D6","S6"]),photo=max(shutters),
        via=max(legs["D6","via-S4"]),forward=min(legs["S6","S4"]))


def aligned(ep,cfg,cal):
    check=verified(ep)
    reg=ep.parent/"registration.json"
    if (cfg["study"]!="development" or cfg["count"]!=6 or
            read(check("start.json"))["registration"]!=digest(reg)):
        raise ValueError("Unsupported check")
    calls=lines(check("private/robot/model_calls.jsonl"))
    grade=read(check("grade.json"))
    label=dict(layout=ep.parent.name,arm=ep.name,seal=digest(ep/"digests.json"),
        registration=digest(reg),completed=grade["strict"],elapsed=grade["elapsed_s"],
        restricted=grade["restricted_s"],calls=grade["sends"])
    item=next(((i,q) for i,q in enumerate(calls,1) if q["input"]["geometry"]["station"]=="S6"),None)
    if not item:
        if grade["strict"]:
            raise ValueError("Lost terminal front")
        return dict(label,stage="earlier-failure",failures=grade["failures"])
    i,q=item
    m=q["input"]
    p=m["current_image_id"]
    if exposures(check,q)[p]["key"]!="S6":
        raise ValueError("Different actual attachment")
    w=len(m.get("pending_surveys",[])) or 1
    if w>1 and (m["pending_surveys"][-1]["image_id"]!=p or
            m["pending_surveys"][-1]["station"]!="S6"):
        raise ValueError("Unverified terminal bundle")
    start=q["dispatched_monotonic_seconds"]
    finish=q["return_monotonic_seconds"]
    check("private/flight/flight.jsonl")
    _,body,unclosed=clock_data(ep)
    if unclosed:
        raise ValueError("Unfinished movement on this history")
    following=[r for r in body if r[0]>=start]
    # Mandatory spare finishes before considering a different station.
    spare=[r for r in following if r[0]<finish and r[2:]==("photo","S6")]
    if len(spare)>1 or (spare and (spare[0]!=following[0] or spare[0][1]>finish)):
        raise ValueError("Different treatment of the spare")
    ready=spare[0][1] if spare else start
    if spare:
        following=following[1:]
    if finish-ready<.04:
        raise ValueError("Response already received at the observation cutoff")
    occupied=any(r[0]<ready+.04 for r in following)
    prefix=Prefix(w,occupied,True)
    displacement=sum(min(b,finish)-a for a,b,_,_ in following if a<finish)
    if bool(displacement)!=occupied:
        raise ValueError("A move would begin after inspecting the observed prefix")
    label.update(call=i,front_hash=q["image_sha256"][-1],prefix=asdict(prefix),
        cutoff_s=ready-start+.04,spare_s=ready-start,service_s=finish-start)
    if q.get("error"):
        if q["error"]["code"]!="timeout" or grade["strict"]:
            raise ValueError("Unaccounted interruption")
        return dict(label,stage="timeout",after=asdict(After(finish-ready,cal["out"],cal["photo"],
                  cal["back"],displacement,False,False)))
    approved=next(x for x in lines(check("private/robot/scheduler.jsonl"))
                    if x["event"]=="receipt" and x["call"]==i)
    value,=[r["facts"]["cracked"] for r in q["output"].get("records",[])
               if r.get("object_id")=="S6" and r.get("evidence_image_id")==p
               and type(r.get("facts",{}).get("cracked")) is bool]
    if "S6" not in approved["accepted"] or (grade["strict"] and
            grade["evidence"]["S6"]["source"]!=p):
        raise ValueError("Unbound terminal response")
    first=next((r for r in following if r[2]=="move"),None)
    direct=bool(value and first and first[3]=="D6")
    adopted=direct and grade["strict"]
    charge=None
    move,photo=cal["out"],cal["photo"]
    if direct:
        ix=following.index(first)
        shot=following[ix+1]
        if first[0]<finish or shot[2:]!=("photo","D6") or not first[1]<=shot[0]:
            raise ValueError("The previous task did not authorize the leg")
        # Only the corresponding real exposure is transportable in the
        # time model. A post-return S6 shot or a separate S6 request breaks it.
        move,photo=first[1]-first[0],shot[1]-shot[0]
        nxt=next((n for n in range(i,len(calls)) if
                  calls[n]["input"]["geometry"]["station"]=="D6"),None)
        if nxt is None or calls[nxt]["dispatched_monotonic_seconds"]<shot[1]:
            raise ValueError("No later ID service in the actual run")
        sent=calls[nxt]
        shot_id=sent["input"]["current_image_id"]
        src=exposures(check,sent)[shot_id]
        if src["key"]!="D6" or not shot[0]<=src["received"]<=shot[1]:
            raise ValueError("Wrong close-up source")
        if adopted:
            cited=grade["evidence"]["D6"]
            if (cited["call"]!=nxt+1 or cited["source"]!=shot_id or
                    cited["exposure"]!=src["exposure"]):
                raise ValueError("The first actual photo was not adopted")
        charge=nxt-i
        direct=direct and ix==0 and charge==0
    via=bool(not direct and first and first==following[0] and first[3]=="via-S4")
    after=After(finish-ready,move,photo,cal["back"],displacement,direct,True)
    return dict(label,stage="answered",value=value,first=first[3] if first else None,
                old_first_adopted=adopted,intervening=charge,via=via,after=asdict(after))


def estimate(raw,cal,rejoin,*,chronological=False):
    population=[]
    for e in raw:
        if "prefix" not in e:
            continue
        x=dict(e["after"])
        if rejoin and e.get("via"):
            x.update(restore=max(0.,cal["via"]-cal["forward"]))
        population.append((e["layout"],Prefix(**e["prefix"]),After(**x)))
    values=[]
    for e,(group,prefix,x) in zip((r for r in raw if "prefix" in r),population):
        others=[v for v in population if v[0]!=group and (not chronological or v[0]<group)]
        t=perf_counter()
        choice=choose(prefix,others)
        wall=perf_counter()-t
        arms={k:price(x,k) for k in MODES}
        gains={k:v["gain"] for k,v in arms.items()}
        gains.update({"idle-"+k:0. if prefix.occupied else v["gain"] for k,v in arms.items()})
        gains["history"]=(gains[choice["selected"]] if choice["selected"] in MODES else
                          -choice["charge"] if x.settled else 0.)
        values.append(dict(layout=group,arm=e["arm"],completed=e["completed"],charge=x.restore,
                           result=choice,clocks=arms,delta=gains,decide_ms=wall*1000))
    summary={}
    for k in values[0]["delta"]:
        gains=[r["delta"][k] for r in values if r["completed"]]
        summary[k]=dict(total=sum(gains),losses=sum(v<0 for v in gains),wins=sum(v>0 for v in gains),
                ties=sum(v==0 for v in gains),mean_success_s=mean(gains),
                # Keeping all failures at their original penalty can only
                # describe time sensitivity conditional on unchanged grading.
                mean_fixed_status_s=sum(gains)/len(raw))
    return dict(positions=values,diagnostics=summary)


def analyze():
    cal=anchors()
    raw=[]
    for i in range(4,17):
        g=BASE/("row-dev%02d"%i)
        cfg=read(g/"registration.json")["config"]
        raw.extend(aligned(g/k,cfg,cal) for k in cfg["order"] if k not in EXCLUDE)
    joined=[v for v in raw if v.get("old_first_adopted")]
    prior=[v for v in raw if v["completed"]]
    missed=[v for v in raw if v["completed"] and v.get("value") is False and v["after"]["displaced"]>0]
    tables={}
    for a in ("all","flexed"):
        for k,b in (("first",joined),("same-next-request",[v for v in joined if v["after"]["direct"]])):
            u=[v for v in b if a=="all" or v["arm"]==a]
            shots=sum(v["after"]["shutter"] for v in u)
            travel=sum(v["after"]["move"] for v in u)
            elapsed=sum(v["elapsed"] for v in prior if a=="all" or v["arm"]==a)
            tables[a+"-"+k]=dict(n=len(u),photo=shots,motion=travel,elapsed=elapsed,
                 optimistic_fraction=(shots+travel)/elapsed,shutter_fraction=shots/elapsed)
    return dict(source=digest(Path(__file__)),archive=raw,calibration=cal,bounds=tables,
        negatives=dict(prior_parallel=len(missed),lost_s=sum(v["after"]["displaced"] for v in missed)),
        strict_actions=sum(choose(Prefix(v["prefix"]["width"],False,False),())["selected"]!="existing"
                           for v in raw if "prefix" in v),
        return_to_start=estimate(raw,cal,False),conditional_join=estimate(raw,cal,True),
        chronological_restore=estimate(raw,cal,False,chronological=True),
        chronological_join=estimate(raw,cal,True,chronological=True),
        scope="New hypothetical permission. Old attempts keep actual statuses. The first 40ms and mandatory "
              "spare are observed at decision time. Retain all calls, ID judgment, and failed attempts. "
              "No claim for map access, authorization from an old reply, or quality of an unseen camera. "
              "Direct S4 rejoin is a separate hypothetical clock. No controller uses current group outcomes.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    if args.out.exists():
        p.error("Fresh file required")
    result=analyze()
    write(args.out,result)
    print(len(result["archive"]),result["bounds"],result["negatives"])
    for k in ("return_to_start","conditional_join","chronological_restore","chronological_join"):
        print(k,{a:round(v["total"],3) for a,v in result[k]["diagnostics"].items()})
