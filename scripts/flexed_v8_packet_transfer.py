"""Hold the actual sources fixed. Assess continuation transport separately.

A correct photograph verdict does not imply an identical next action.
No prefix permission, route or action duration is donated across episodes.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

from research.flexed_v8 import packet_stage as policy
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_terminal_fronts import ROOT,front,fixed
from scripts.flexed_v8_packet_replay import verified, exposures
from scripts.flexed_v8_packet_envelope import CFG
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data


def facts(q,fields):
    """One reply, one attachment per stated fact, no invented negatives."""
    claims=(q.get("output") or {}).get("records",[])
    out={}
    for k,name in fields.items():
        rows=[v for v in claims if v.get("object_id")==k and name==v.get("evidence_image_id")]
        if len(rows)==1:
            value=(rows[0].get("facts") or {}).get("cracked")
            if type(value) is bool:
                out[k]=value
    return out


def fixed_answers():
    for root in (ROOT,front.ROOT):
        spec=read(root/"registration.json")
        # Independent legacy grader is applied only to these sealed questions.
        grade={r["pair"]:r for r in fixed.assess(spec,root)}
        if len(grade)!=len(spec["order"]):
            raise ValueError("Missing sealed response")
        for name,q in fixed.verify_registration(spec,root):
            fields={x["station"]:x["image_id"] for x in q["input"]["pending_surveys"]}
            if list(fields)!=["S4","S5","S6"]:
                continue
            ep=BASE/name/"flexed"
            check=verified(ep)
            calls=lines(check("private/robot/model_calls.jsonl"))
            logs=lines(check("private/robot/scheduler.jsonl"))
            check("private/flight/flight.jsonl")
            shots=exposures(check,q)
            originals=calls[4:7]
            if ([v["input"]["current_image_id"] for v in originals]!=list(fields.values()) or
                    [v["image_sha256"][-1] for v in originals]!=q["image_sha256"][1:] or
                    any(shots[p]["key"]!=k for k,p in fields.items())):
                raise ValueError("Unmatched exposure")
            seen={}
            errors=[]
            for (k,p),r in zip(fields.items(),originals):
                if r.get("error"):
                    errors.append(r["error"]["code"])
                    continue
                if exposures(check,r)[p]["exposure"]!=shots[p]["exposure"]:
                    raise ValueError("Not the same camera event")
                seen.update(facts(r,{k:p}))
            actual=facts(q,fields)
            old=next(v for v in logs if v["event"]=="receipt" and v["call"]==4)
            due=[k for k in old["remaining"] if k.startswith("D")]
            added=["D"+k[1:] for k,v in actual.items() if v]
            before=next((v for v in logs if v["event"]=="work-update" and v["call"]==4),{})
            move=(q.get("output") or {}).get("action") or {}
            goal=move.get("goal")
            single=(originals[-1].get("output") or {}).get("action")
            ready=bool(not errors and len(seen)==3 and grade[name]["strict"])
            first=next((k for a,b,typ,k in clock_data(ep)[1] if typ=="move" and k.startswith("D")
                    and a>=originals[-1]["dispatched_monotonic_seconds"]),None)
            yield dict(group=name,complete_single=len(seen)==3 and not errors,complete_joint=grade[name]["strict"],
                 shared_exposures=len(fields),issued=bool(before.get("on_owed")),errors=errors,
                 same_values=actual==seen if ready else None,same_move=move==single if ready else None,
                 old=due,new=added,after=sorted(due+added),joint_action=move,single_action=single,
                 first_single_detail=first if ready else None,released_old_goal=goal in due,
                 strict_negative=bool(grade[name]["strict"] and goal in due and not added),
                 compatible=bool(grade[name]["strict"] and goal in due and move.get("type")=="move"),
                 assumption="Endpoint check only. No previous explicit postponement donated.")


def historical(h,opt):
    rows=h["open_packets"]
    grouped=Counter((q["known"],q["status"]) for q in rows)
    estimates=[]
    for k in (1,2):
        tag=dict(known=k,outstanding=k)
        choice=policy.benefit(tag,h,0.,5.4,5.4,opt)
        subgroup=[q for q in rows if q["known"]==k]
        estimates.append(dict(known=k,groups=len(set(q["group"] for q in subgroup)),
                    count=len(subgroup),states={s:grouped[k,s] for s in ("restore","timeout","use")},
                    illustrative=choice))
    return estimates


def counterexamples():
    """A hypothetical rule uses only the observed count. It is never dispatched."""
    rows=[]
    for first in product((False,True),repeat=3):
        if sum(first)!=2:
            continue
        for last in product((False,True),repeat=3):
            rows.append(dict(count=sum(first+last),prefix=first,last=last,
                       predicted_no_further=True,actual_no_further=not any(last)))
    return rows


def compare(log):
    rows=read(log)["rows"]
    old={r["mask"]:r for r in rows if r["behavior"]=="same" and not r["same_owed_goal"]}
    new={r["mask"]:r for r in rows if r["behavior"]=="same" and r["same_owed_goal"]}
    if len(old)!=8 or set(old)!=set(new):
        raise ValueError("Incomplete mask set")
    out=[]
    for k,r in new.items():
        v=old[k]
        event=r["packet_stages"][-1]
        if (not (r["complete"] and v["complete"]) or r["questions"]!=v["questions"]
                or r["order"][:7]!=v["order"][:7] or event["event"]!="packet-stage-continued"
                or sorted(event["owed"])!=["D%d"%(i+1) for i,b in enumerate(k) if b=="1"]):
            raise ValueError("Not a common supported path")
        extra=len(v["order"])-len(r["order"])
        if (extra not in (0,2) or extra and v["order"][7:9]!=["S6","via-S4"]
                or v["order"][7+extra:]!=r["order"][7:]):
            raise ValueError("Mismatch outside the action under test")
        out.append(dict(mask=k,leg_difference=extra,added=event["added"],delivered=r["records"]))
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--control",type=Path,required=True)
    p.add_argument("--history",type=Path,required=True)
    a=p.parse_args()
    observed=list(fixed_answers())
    masks=counterexamples()
    options=compare(a.control)
    h=historical(read(a.history),read(CFG)["policy"])
    write(a.out,dict(fixed=observed,distribution=h,synthetic_count=masks,operational_pairs=options,
          sources={str(q):digest(q) for q in (Path(__file__),Path(policy.__file__),a.history,a.control,CFG,
                  ROOT/"registration.json",front.ROOT/"registration.json")},
          scope="Paired task-state and actuator tests. No natural completion or latency estimate."))
    print("joint, single, same answer, same action",len(observed),
        *[sum(bool(v[k]) for v in observed) for k in ("complete_single","same_values","same_move")])
    print("count assumption counterexamples",sum(not v["actual_no_further"] for v in masks),len(masks))
    print("eliminated one reversal",sum(bool(v["leg_difference"]) for v in options),len(options))
