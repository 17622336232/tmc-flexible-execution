"""Export old service times and test the role mismatch without running a task."""
from argparse import ArgumentParser
from statistics import mean
from research.flexed_v8.decision_clocks import support
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit

ROOT=BASE/"survey-decision-clocks-01"
TASKS=("row-cross05","row-cross06","row-cross07","row-cross08")
CALLS=("original","flexed")
SITES=("S1","S2","S3","S4")


def measure(folder,config):
    a=audit(folder,config)
    c=lines(folder/"private/robot/model_calls.jsonl")
    if not c or c[0]["input"]["geometry"]["station"]!="H":
        raise ValueError("No ordinary start")
    if c[0].get("error"):
        if (len(c)!=1 or c[0]["error"].get("code")!="timeout"
                or a["passed"] or a["restricted_s"]!=config["deadline"]):
            raise ValueError("Unresolved initial loss")
        return "initial",None
    values=[]
    for step,site in enumerate(SITES,1):
        if step>=len(c):
            return "failed",None
        r=c[step]
        job=a["jobs"][step]
        if (r["input"]["geometry"]["station"]!=site or r.get("error")
                or r["input"].get("pending_surveys") or job["accepted"]!=[site]
                or job["n"]!=(2 if step==1 else 3) or job["role"]!="move"):
            return "failed",None
        values.append(r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"])
    if not a["passed"]:
        return "failed",None
    return "complete",values


def export():
    controls=[]
    pairs=[]
    lineage={}
    def mark(p):
        lineage[str(p)]=digest(p)
    for n,key in enumerate(TASKS):
        folder=BASE/key
        reg=folder/"registration.json"
        cfg=read(reg)["config"]
        if cfg["study"]!="development" or cfg["transfer"].get("mode")!="survey" or cfg["id"]!=key:
            raise ValueError("Unexpected cohort")
        mark(reg)
        block=dict(block=n,series=[],startup_failed=0,after_entry_failed=False)
        for method in CALLS:
            arm=folder/method
            mark(arm/"digests.json")
            state,values=measure(arm,cfg)
            if state=="complete":
                block["series"].append(values)
            elif state=="initial":
                block["startup_failed"]+=1
            else:
                block["after_entry_failed"]=True
        controls.append(block)
    source=BASE/"cross-choice-reading-01"
    mark(source/"summary.json")
    mark(source/"registration.json")
    registered=read(source/"registration.json")
    frozen=read(source/"summary.json")
    if [v["key"] for v in frozen]!=["5-choice","6-choice"] or registered["order"]!=[v["key"] for v in frozen]:
        raise ValueError("Not the precommitted reading set")
    for n,v in enumerate(frozen):
        arm=source/v["key"]
        mark(arm/"digests.json")
        seals=read(arm/"digests.json")
        if (any(digest(arm/k)!=h for k,h in seals.items())
                or read(arm/"start.json")["registration"]!=digest(source/"registration.json")):
            raise ValueError("Changed reading input")
        c,=lines(arm/"model_calls.jsonl")
        ref=registered["inputs"][v["key"]]
        t=c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"]
        if (t!=v["duration"] or c["input"]!=ref["payload"] or c["image_sha256"]!=ref["images"]
                or c["model"]!="gpt-6.1-terra" or c["reasoning_effort"]!="medium"):
            raise ValueError("Different measurement")
        pairs.append(dict(block=n,seconds=t,valid=bool(v["valid"] and v["return_authorized"]
                                                     and v["correct"]==4 and not v["error"])))
    return dict(blocks=controls,paired=pairs),lineage


def compare(blocks,calibration):
    """A pure time diagnostic. Never fit on the held-out layout.

    No motion is fitted. Price just the four queries' sum, across all
    episode arms. The actual deployment uses physical clocks as well.
    Three training layouts in a fold do not clear the online threshold.
    """
    if len(calibration)!=4 or not all(v["valid"] and v["usable"] for v in calibration):
        raise ValueError("Need the frozen independent single-camera reference")
    unadjusted=sum(v["single"] for v in calibration)
    rows=[]
    for b in blocks:
        others=[v for v in blocks if v["block"]!=b["block"]]
        if not b["series"] or not others or len(others)!=len(blocks)-1:
            raise ValueError("Missing time block")
        before=min(sum(d) for v in others for d in v["series"])
        for t in b["series"]:
            value=sum(t)
            rows.append(dict(block=b["block"],observed_s=value,reference_s=unadjusted,
                             predicted_s=before,reference_abs_s=abs(value-unadjusted),
                             adjusted_abs_s=abs(value-before)))
    def balanced(k):
        return mean(mean(x[k] for x in rows if x["block"]==b["block"]) for b in blocks)
    return dict(rows=rows,macro_reference_mae_s=balanced("reference_abs_s"),
                macro_adjusted_mae_s=balanced("adjusted_abs_s"),
                better=sum(x["adjusted_abs_s"]<x["reference_abs_s"] for x in rows),
                note="Development error diagnosis only. Six sequences and four layouts, no group-time holdout.")


def check():
    clocks,lineage=export()
    if not support(clocks,4,48):
        raise ValueError("Unsupported, do not register a new decision")
    for name,items in (("clocks",clocks),("lineage",lineage)):
        if read(ROOT/(name+".json"))!=items:
            raise ValueError("Changed source")
    return clocks


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("mode",choices=("run","verify"))
    args=ap.parse_args()
    clocks,lineage=export()
    report=compare(clocks["blocks"],read(BASE/"cross-survey-calibration-01/clocks.json"))
    if args.mode=="run":
        ROOT.mkdir()
        write(ROOT/"clocks.json",clocks)
        write(ROOT/"lineage.json",lineage)
        write(ROOT/"report.json",report)
    elif report!=read(ROOT/"report.json"):
        raise ValueError("Changed analysis")
    check()
    print(len(report["rows"]),report["better"],report["macro_reference_mae_s"],
          report["macro_adjusted_mae_s"],digest(ROOT/"clocks.json"))
