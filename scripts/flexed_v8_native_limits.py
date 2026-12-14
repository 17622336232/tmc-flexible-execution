"""After sealing only. No additional calls or simulated successful answers.

The hash-pinned native loop permits facts + one move OR one submit.
Each required site needs a separate visit. A record-only command pays
a question but does none of these visits. Extra moves are not charged
here, so the resulting request count is only a necessary condition.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit


def limits(count,required,cap,decisions):
    """Compare returned obligations with an independent final-size lower bound."""
    if not (0<count<=required<=2*count and cap>=len(decisions)):
        raise ValueError("Unknown mobile assignment")
    faces={"S"+str(i+1) for i in range(count)}
    details={"D"+x[1:] for x in faces}
    released=set()
    extra=0
    at_first=None
    known_first=None
    stream=[]
    repeated=[]
    for n,d in enumerate(decisions,1):
        if d["call"]!=n or set(d["accepted"]+d["remaining"])-faces-details:
            raise ValueError("Unmatched receipt")
        released.update(details.intersection(d["accepted"]+d["remaining"]))
        extra+=int(d["kind"] in ("record","observe"))
        # No future positives or readings in this count. A later correction
        # could change the set of obligations, so this is conditional on them.
        known=count+len(released)+2+extra
        retrospective=required+2+extra
        if known>cap and known_first is None:
            known_first=n
        if retrospective>cap and at_first is None:
            at_first=n
        stream.append(dict(call=n,extra=extra,conditional_floor=known,retrospective_floor=retrospective))
        if n>1 and decisions[n-2]["kind"]=="record" and d["kind"]=="move" and not d["accepted"] and (
                d["at"]==decisions[n-2]["at"] and d["image"] and d["image"]!=decisions[n-2]["image"]):
            repeated.append(dict(call=n,at=d["at"],seconds=d["seconds"]))
    return dict(initial_floor=required+2,initial_slack=cap-required-2,after_prefix_floor=required+2+extra,
                record_or_observe=extra,first_unavoidable_after=at_first,
                first_over_on_released=known_first,prefixes=stream,repeated_moves=repeated,
                spent_on_these_moves_s=sum(v["seconds"] for v in repeated))


def study(ep):
    if ep.name!="original" or not (ep/"digests.json").is_file():
        raise ValueError("Only sealed native missions")
    cfg=read(ep.parent/"registration.json")["config"]
    a=audit(ep,cfg)
    if cfg["count"]!=6:
        raise ValueError("Keep the six-cabinet comparison separate")
    calls=lines(ep/"private/robot/model_calls.jsonl")
    receipts={q["call"]:q for q in lines(ep/"private/robot/scheduler.jsonl") if q["event"]=="receipt"}
    decisions=[]
    for i,c in enumerate(calls,1):
        if c.get("error"):
            if i!=len(calls):
                raise ValueError("Nonterminal service error")
            break
        if i not in receipts:
            raise ValueError("Missing native ledger entry")
        action=c["output"]["action"]
        d=c["input"]
        row=receipts[i]
        decisions.append(dict(call=i,kind=action["type"],at=d["geometry"]["station"],image=d["current_image_id"],
                 accepted=row["accepted"],remaining=row["remaining"],
                 seconds=c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"]))
    if len(decisions)!=len(receipts):
        raise ValueError("Unmatched release")
    result=limits(cfg["count"],a["required"],cfg["per_arm"],decisions)
    if result["after_prefix_floor"]>a["dispatched"] and a["passed"]:
        raise ValueError("Count assumption contradicted by actual delivery")
    from scripts.flexed_v8_milestones import stages
    from scripts.flexed_v8_mobile_analysis import clock_data
    reached=stages(ep)
    jobs,body,_=clock_data(ep)
    for repeat in result["repeated_moves"]:
        n=repeat["call"]
        u=jobs[n-2][1]
        v=jobs[n-1][1]
        shots=[z-t for t,z,k,p in body if u<=t<=z<=v and k=="photo" and p==repeat["at"]]
        if len(shots)!=1 or any(k=="move" for t,z,k,p in body if u<=t<v):
            raise ValueError("Same-site continuation has changed")
        repeat.update(shutter_s=shots[0],return_to_return_s=v-u)
    result.update(same_site_s=sum(v["return_to_return_s"] for v in result["repeated_moves"]),
                  actual_verified=reached["valid"],at_home_s=reached["home_s"],all_bound_s=reached["all_evidence_s"])
    return dict(group=cfg["id"],seal=digest(ep/"digests.json"),cap=cfg["per_arm"],sent=a["dispatched"],
                passed=a["passed"],received=len({k for d in decisions for k in d["accepted"]}),
                delivered=a["delivered"],elapsed=a["elapsed_s"],wait_s=a["wait_s"],shots=a["shots"],
                failure=a["errors"],budget_stop="ModelAttemptLimitExceeded" in a["errors"],**result)


def series():
    groups=["row-dev%02d"%n for n in range(4,21)]+["row-pressure%02d"%n for n in (3,4,5)]
    rows=[study(BASE/g/"original") for g in groups]
    return dict(rows=rows,source=digest(Path(__file__)),
                missing_original_in_pressure=["row-pressure01","row-pressure02"],
                scope="Post-run native decision floor only. A request limit not contradicted by this floor "
                "does not predict success. Observed same-site move time is not an identified saving.")


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    target=ap.parse_args().out
    data=series()
    write(target,data)
    for group in ("row-dev","row-pressure"):
        print(group,Counter((q["initial_slack"],q["budget_stop"],q["passed"])
            for q in data["rows"] if q["group"].startswith(group)))
