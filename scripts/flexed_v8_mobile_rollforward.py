"""Replay only up to the first changed decision of the six-bay trial."""
from argparse import ArgumentParser
from itertools import combinations,product
from pathlib import Path
from statistics import mean,median
from research.flexed_v8.history import digest,percentile
from research.flexed_v8.mobile import Costs,Ledger,State,select
from research.flexed_v8.referee import read,lines
from research.flexed_v8.intent import Intention
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_mechanism import ROOT,simulate


def omission_check(count=6):
    sites=tuple("S%d"%i for i in range(1,count+1))
    prior=Intention(sites)
    pass_ok=fail_closed=false_accept=false_reject=0
    for fulfilled in product((False,True),repeat=count):
        # A confirmed shell says nothing about a still missing close-up.
        known={k:True for k,ok in zip(sites,fulfilled) if ok}
        for listed in product((False,True),repeat=count):
            sweep=[k for k,yes in zip(sites,listed) if yes]
            work=dict(sweep=sweep,detail_if="cracked",finish="H")
            decision=prior.update(sites,dict(work=work),known,False)
            expected=all(k in known or k in sweep for k in sites)
            if expected and decision.order:
                # Ensure the rule never forgets triggered but unfilled detail work.
                state=State(decision.order,known,sites[0],0.,700,13,2,230)
                if set(state.work())!={("D"+k[1:] if k in known else k) for k in sites}:
                    raise ValueError("Lost an open obligation")
                pass_ok+=1
            elif not expected and not decision.order:
                fail_closed+=1
            elif expected:
                false_reject+=1
            else:
                false_accept+=1
    return dict(complete=pass_ok,incomplete=fail_closed,false_accept=false_accept,false_reject=false_reject)


def prefix_replay():
    """The next reply is not loaded. Do not assume changed actions succeed."""
    group=ROOT/"row-dev04"
    episode=group/"flexed"
    cfg=read(group/"registration.json")["config"]
    robot=episode/"private/robot"
    manifest=read(episode/"digests.json")
    for relative in ("private/robot/model_calls.jsonl","private/flight/flight.jsonl","private/robot/scheduler.jsonl"):
        if digest(episode/relative)!=manifest[relative]:
            raise ValueError("Unsealed prefix")
    log=lines(episode/"private/flight/flight.jsonl")
    history=read(cfg["history"])
    costs=Costs(log[0]["goals"],dict(history,leg_span=cfg["policy"]["leg_span"]))
    sites=tuple("S%d"%i for i in range(1,7))
    ledger=Ledger(sites,log[0]["epoch"])
    spec=Intention()
    receipts={r["call"]:r for r in lines(robot/"scheduler.jsonl") if r["event"]=="receipt"}
    with (robot/"model_calls.jsonl").open() as stream:
        prev=None
        for i,line in enumerate(stream,1):
            # The trial is read one line at a time. For the divergent call
            # use just the immutable dispatch portion, never its outcome.
            import json
            raw=line.split(', "output":',1)[0].split(', "error":',1)[0]
            dispatch=json.loads(raw+"}" if len(raw)<len(line) else raw)
            now=dispatch["dispatched_monotonic_seconds"]
            data=dispatch["input"]
            loc=data["geometry"]["station"]
            if not ledger.offer and spec.order:
                # Truncate every sensor clock at the start of this dispatch.
                before=[v for v in log if v["t"]<=now]
                flight=0.
                start=None
                at="H"
                for v in before:
                    if v["event"]=="move_start":
                        start=v["t"]
                    elif v["event"]=="move_end":
                        duration=v["t"]-start
                        flight+=duration
                        costs.update(at,v["key"],duration)
                        at=v["key"]
                    elif v["event"]=="camera_start":
                        camera=v["t"]
                    elif v["event"]=="camera_end":
                        costs.update(at,at,0.,photo=v["t"]-camera)
                state=State(spec.order,ledger.facts,loc,0.,log[0]["until"]-now,
                      cfg["per_arm"]-i,len(dispatch["image_sha256"]),cfg["motion_budget"]-flight)
                result=select(state,costs,cfg["policy"])
                return dict(prior_calls=i-1,dispatch=i,at=loc,unpaid=state.work(),proposal=prev,
                        restored_scope=list(spec.order),decision=result,
                        warning="Proposal only. No fresh map query, no movement and no changed outcome imputed.")
            call=json.loads(line)
            output=call.get("output") or {}
            prev=output.get("work")
            receipt=receipts[i]
            attached={k:read(robot/(k+".json")) for k in receipt["source_ids"]}
            if any(v["sha256"] not in call["image_sha256"] or v["received"]>now for v in attached.values()):
                raise ValueError("Invalid historical source")
            accepted=ledger.accept(output,attached,receipt["t"])
            if loc in accepted:
                costs.feedback.append((loc,call["return_monotonic_seconds"]-call["dispatched_monotonic_seconds"]
                                       if cfg["policy"].get("dispatch_clock") else call["wall_seconds"]))
            spec=spec.update(sites,output,ledger.facts,ledger.conflict)
    raise ValueError("The original missing proposal no longer reproduced")


def repeated_records(group):
    root=ROOT/group
    issues=[]
    for name in read(root/"registration.json")["config"]["order"]:
        ep=root/name
        if not (ep/"digests.json").is_file():
            continue
        records=lines(ep/"private/robot/model_calls.jsonl")
        for i,(first,second) in enumerate(zip(records,records[1:]),1):
            action=(first.get("output") or {}).get("action") or {}
            if action.get("type")!="record":
                continue
            src=first["input"]["geometry"]["station"]
            if not src.startswith("S") or second["input"]["geometry"]["station"]!=src:
                continue
            answer=second.get("output") or {}
            later=answer.get("action") or {}
            positive=any(r.get("object_id")==src and r.get("facts",{}).get("cracked") is True
                         for r in first["output"].get("records",[]))
            if positive and later.get("type")=="move" and not answer.get("records"):
                issues.append(dict(arm=name,step=i,station=src,
                        seconds=second["return_monotonic_seconds"]-second["dispatched_monotonic_seconds"]))
    return issues


def main():
    ap=ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    cases=omission_check()
    if cases["false_accept"] or cases["false_reject"]:
        raise ValueError("Residual coverage check failed")
    prefix=prefix_replay()
    out=dict(prefix=prefix,enumeration=cases,repeated={k:repeated_records(k) for k in ("row-dev03","row-dev04")})
    write(args.out,out)
    print(cases,prefix["at"],prefix["unpaid"],prefix["decision"]["selected"],prefix["decision"].get("target"))
    print({k:(len(v),sum(q["seconds"] for q in v)) for k,v in out["repeated"].items()})


if __name__=="__main__":
    main()
