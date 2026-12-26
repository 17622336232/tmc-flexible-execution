"""Forensic decomposition of the frozen primary camera study, no client."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictReader
from pathlib import Path
from statistics import mean,median
from research.flexed_v8.service_exposure import issue_class,survival,partial
from research.flexed_v8.panel_timing import service_span
from scripts.flexed_v8_context_measure import legs,platform,save
from scripts.flexed_v8_split_resume import position
from scripts.flexed_v8_split_trial import ROOT,read,digest,lines

GRADE="f67c01b387bc110bde79f9eb8091bfe4cde938512dff870ca8cf5bed811b1a0a"
BANK_HASH="3d058000a6367421c8436981a3fcc53292e387ced8970480756ee2f9eaf7dd46"
DECISION="40bcd8c56263e75df9fe9a1b6c011392d6b2dc3cf97f527bc2a66fbca595a42e"
VERSION={"blocked":"campus","cracked":"equipment"}


def event_rows():
    if digest(ROOT/"accuracy.csv")!=GRADE or digest(ROOT/"gate/decision.json")!=DECISION:
        raise ValueError("Incorrect historical study")
    score=list(DictReader((ROOT/"accuracy.csv").read_text().splitlines()))
    if len(score)!=48:
        raise ValueError("Missing measurement")
    for i,row in enumerate(score):
        p=position(i)
        f=p/"model_calls.jsonl"
        if digest(f)!=read(p/"sealed.json")["files"][f.name]:
            raise ValueError("Changed service evidence")
        c,=lines(f)
        label=issue_class(c)
        if (row["status"]=="timeout")!=(label=="no-connection") or label not in ("returned","no-connection"):
            raise ValueError("This stress only models recorded pre-connection losses")
        yield dict(turn=i+1,case=int(row["position"]),field=row["field"],width=int(row["width"]),
             status=label,seconds=float(row["seconds"]),upload=float(row["write"]) if row["write"] else None,
             measured=int(row["parsed"]),correct=int(row["correct"]))


def loss_tape():
    return tuple(v["status"]=="no-connection" for v in event_rows())


def breakdown(events):
    for field in (*VERSION,"both"):
        for size in (1,3,4,0):
            scope=[v for v in events if (not size or v["width"]==size) and (field=="both" or v["field"]==field)]
            times=[v["seconds"] for v in scope if v["status"]=="returned"]
            yield dict(field=field,width=size or "all",trials=len(scope),received=len(times),
                   failures=len(scope)-len(times),requested=sum(v["width"] for v in scope),
                   verified=sum(v["correct"] for v in scope),returned_mean_s=mean(times) if times else None,
                   returned_median_s=median(times) if times else None,
                   all_service_s=sum(v["seconds"] for v in scope),
                   never_connected_s=sum(v["seconds"] for v in scope if v["status"]!="returned"))


def frozen():
    file=ROOT/"observed.json"
    if digest(file)!=BANK_HASH:
        raise ValueError("Camera clock group does not match")
    return read(file)["split_history"]


def barrier():
    mobile=platform()
    for row in frozen():
        walk=legs(mobile,VERSION[row["field"]])
        out=dict(field=row["field"],layout=int(row["block"].split("-")[1]))
        for mode,w in (("each",walk),("split",walk[-1:]),("joint",())):
            data=row[mode]
            ok=data["status"]=="complete" and all(t is not None for t in data["write_s"])
            out[mode+"_s"]=service_span(data,w) if ok else None
        together=all(out[k+"_s"] is not None for k in ("each","split","joint"))
        out["all_match"]=together
        out["joint_over_split_s"]=out["split_s"]-out["joint_s"] if together else None
        out["joint_over_each_s"]=out["each_s"]-out["joint_s"] if together else None
        yield out


def application(pattern):
    """Post hoc stress of the historical call *counts* on their unchanged paths.

    Keep an existing failure at 720. Charge an otherwise successful task
    the same cap if any of those calls hits a new outage. This is a stress
    sensitivity, not an estimate of the past failure rate or of recovery.
    """
    for cohort,name in ((74,"JOINT"),(81,"FIELD")):
        raw=list(DictReader(Path("docs/FLEXED_V8_"+name+"_METRICS.csv").read_text().splitlines()))
        if len(raw)!=28 or len(set((x["group"],x["method"]) for x in raw))!=len(raw):
            raise ValueError("A sealed episode is missing")
        for method in ("original","srdrone","typefly","flexed"):
            all_rows=[v for v in raw if v["method"]==method]
            common=[v for v in all_rows if all(w["passed"]=="True" for w in raw if w["group"]==v["group"])]
            for key,keep in (("all",all_rows),("four-way",common)):
                for regime in survival(pattern,1):
                    prices=[]
                    for v in keep:
                        risk=survival(pattern,int(v["dispatched"]))[regime]
                        if v["passed"]!="True":
                            risk=0.
                        prices.append(partial(float(v["restricted_s"]),risk))
                    yield dict(cohort=cohort,method=method,scope=key,tasks=len(keep),regime=regime,
                           survival=mean(1-p.failure_high for p in prices),
                           restricted_s=mean(p.upper for p in prices))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("prefix",type=Path)
    out=parser.parse_args().prefix
    raw=list(event_rows())
    pattern=loss_tape()
    for tag,source in (("EVENTS",raw),("WIDTH",breakdown(raw)),("BARRIER",barrier()),
                       ("EXPOSURE",[dict(calls=k,**survival(pattern,k)) for k in range(1,15)]),
                       ("TRANSFER",application(pattern))):
        save(out,tag,source)
    print("timeout positions",[x["turn"] for x in raw if x["status"]!="returned"])
    print(list(breakdown(raw))[-1])
