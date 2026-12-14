"""Pair actual released instructions with the clock of their own receipt.

Read only committed front observations, their attachment evidence, and
the responses delivered to those requests. No grades, unsafe local images,
current-layout clocks or fixture manifest are model inputs.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_packet_replay import verified,exposures
from scripts.flexed_v8_mobile_analysis import BASE

FIRST=("S1","S2","S3")
LAST=("S4","S5","S6")


def identify(q,check,group,source):
    fields=q["input"].get("pending_surveys",())
    if tuple(v["station"] for v in fields)!=LAST:
        return None
    shown=exposures(check,q)
    if (set(v["key"] for v in shown.values())!={"H",*LAST}
           or any(shown[z["image_id"]]["key"]!=z["station"] for z in fields)):
        raise ValueError("Different assignment on the terminal packet")
    elapsed=q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"]
    entry=dict(source=source,group=group,duration=elapsed,prior_command=None)
    if q.get("error"):
        if q["error"]["code"] not in ("network_error","timeout") or q.get("output"):
            raise ValueError("No verified no-response event")
        return dict(entry,branch="interrupted")
    initial=q["input"].get("records",[])
    facts={r["object_id"]:r["facts"].get("cracked") for r in initial}
    if len(initial)!=3 or set(facts)!=set(FIRST) or any(type(x) is not bool for x in facts.values()):
        raise ValueError("Different outstanding work from the row under study")
    old=next(("D"+k[1:] for k in reversed(FIRST) if facts[k]),None)
    out=q["output"]
    accepted={}
    for z in fields:
        values=[r["facts"]["cracked"] for r in out.get("records",()) if
                 r["object_id"]==z["station"] and r.get("evidence_image_id")==z["image_id"]
                 and type(r.get("facts",{}).get("cracked")) is bool]
        if len(values)!=1:
            raise ValueError("Cannot train on a partial role")
        accepted[z["station"]]=values[0]
    action=out.get("action") or {}
    goal=action.get("goal")
    ordinary=(not out.get("report") and "work" not in out and
        action.get("type")=="move" and action.get("immediate",False) is False
        and not set(action)-{"type","goal","immediate"})
    new={"D"+k[1:] for k in LAST if accepted[k]}
    branch=("same" if ordinary and old and goal==old else
            "changed" if ordinary and goal in new else "undo")
    return dict(entry,branch=branch,target=goal if branch=="changed" else None,
                first_released=old,triggered=len(new))


def delayed(ep,i,qs,prior):
    """A released item is not evidence that a command was actually deferred."""
    f=ep/"private/robot/scheduler.jsonl"
    if i==0 or prior["sources"].get(str(f))!=digest(verified(ep)("private/robot/scheduler.jsonl")):
        raise ValueError("No authenticated preceding action")
    log=lines(f)
    # i is the ordinal of the preceding question, not the terminal one.
    markers=[r for r in log if r["event"]=="postponed" and r["step"]==i and
             r["reason"]=="confirmed-forward-sweep"]
    if not markers:
        return None
    old,=markers
    receipts=[r for r in log if r["event"]=="receipt" and r["call"]==i]
    before,=receipts
    work,=[r for r in log if r["event"]=="work-update" and r["call"]==i]
    target=old["site"]
    expected=dict(type="move",goal=target)
    m=qs[i]["input"]
    recent=m["recent_actions"][-1]
    if (not work["on_owed"] or before["conflict"] or before["violations"]
          or not target.startswith("D") or target not in before["remaining"]
          or [s for s in before["remaining"] if s.startswith("S")]!=list(LAST)
          or not before["t"]<=old["t"]<=qs[i]["dispatched_monotonic_seconds"]
          or qs[i-1]["output"].get("action")!=expected or recent["action"]!=expected
          or recent["feedback"]["ok"] is not False or recent["feedback"]["station"]!="S6"
          or m["last_tool_feedback"]["station"]!="S6" or m["last_tool_feedback"]["ok"] is not True):
        raise ValueError("No actual postponed action matching the prompt")
    k="S"+target[1:]
    if not any(any(r.get("object_id")==k and r["facts"].get("cracked") is True
                  and exposures(verified(ep),q)[r["evidence_image_id"]]["key"]==k
                  for r in q["output"].get("records",[])) for q in qs[:i]):
        raise ValueError("Unbound earlier positive")
    return target


def after_early_visit(q,previous,check):
    """An interleaved D query consumes a different role, even at the same S6.

    Classify the prefix before reading the answer to this last survey.
    The time still contributes to overall service and packet reliability.
    """
    if tuple(v["station"] for v in q["input"].get("pending_surveys",()))!=LAST:
        return False
    details=[z for z in previous if z["input"]["geometry"]["station"].startswith("D")]
    if not details:
        return False
    known={}
    for item in details:
        if item.get("error") or item["return_monotonic_seconds"]>q["dispatched_monotonic_seconds"]:
            raise ValueError("No interleaved receipt")
        seen=exposures(check,item)
        for r in item["output"].get("records",[]):
            if "asset_id" not in r.get("facts",{}):
                continue
            key=r["object_id"]
            ref=r["evidence_image_id"]
            if key not in FIRST or seen[ref]["key"]!="D"+key[1:]:
                raise ValueError("Missing prior real close-up")
            known[key]=(ref,r["facts"]["asset_id"])
    old=q["input"]["records"]
    observed={r["object_id"]:(r["evidence_image_id"],r["facts"]["asset_id"])
              for r in old if "asset_id" in r["facts"]}
    prior={r["object_id"]:r["facts"]["cracked"] for r in old if "cracked" in r["facts"]}
    if (set(prior)!=set(FIRST) or observed!=known or any(prior.get(k) is not True for k in observed)
            or len(old)!=len(prior)+len(known)):
        raise ValueError("Unsupported changed debt")
    return True


def collect(h,interleaved=None):
    """Match all and only clocks in the frozen role history."""
    result=[]
    for kind in ("row-tail-dev01","row-triple-dev01"):
        root=BASE/kind
        file=root/"registration.json"
        expected=h["sources"].get(str(file))
        if not expected:
            continue
        if digest(file)!=expected:
            raise ValueError("Fixed order changed")
        for g,spec in read(file)["inputs"].items():
            d=root/g
            ep=BASE/g/"flexed"
            check=verified(d)
            if (digest(d/"digests.json")!=h["sources"][str(d/"digests.json")]
                  or read(check("start.json"))["registration"]!=expected
                  or digest(ep/"digests.json")!=spec["source"]):
                raise ValueError("Historical source mismatch")
            q,=lines(check("model_calls.jsonl"))
            if (q["input"]!=spec["payload"] or q["image_sha256"]!=spec["images"]
                  or q["instructions_sha256"]!=spec["prompt"]):
                raise ValueError("Not the registered photo question")
            row=identify(q,verified(ep),g,"fixed")
            if row:
                result.append(row)
    for path,wanted in h["sources"].items():
        p=Path(path)
        if (not path.endswith("/private/robot/model_calls.jsonl") or
                not p.parents[3].name.startswith("row-dev")):
            continue
        ep=p.parents[2]
        check=verified(ep)
        if digest(check("private/robot/model_calls.jsonl"))!=wanted:
            raise ValueError("Unsealed response")
        qs=lines(p)
        for i,q in enumerate(qs):
            if after_early_visit(q,qs[1:i],check):
                if interleaved is not None:
                    interleaved.append(dict(group=ep.parent.name,role="after-early-visit",
                        duration=q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"],
                        status=(q.get("error") or {}).get("code","returned")))
                continue
            row=identify(q,check,ep.parent.name,"mobile")
            if row:
                entry=delayed(ep,i,qs,h)
                if entry and row.get("first_released",entry)!=entry:
                    raise ValueError("Unsupported earlier obligation")
                result.append(dict(row,prior_command=entry))
    key=lambda q:(q["group"],q["source"],round(q["duration"],5))
    if sorted(map(key,result))!=sorted(map(key,h.get("terminal_triples",()))):
        raise ValueError("The role history is not an exact accounting")
    return sorted(result,key=key)


def enrich(path):
    h=deepcopy(read(path))
    if "return_instructions" in h or any("row-pressure" in k for k in h["sources"]):
        raise ValueError("Use unmodified ordinary historical observations only")
    h["interleaved_clocks"]=[]
    observations=collect(h,h["interleaved_clocks"])
    # The complete list remains on disk as a transport-sensitivity audit.
    # Only an actual matching physical postponement prices a continuation.
    h["return_instructions"]=[x for x in observations if x["source"]=="mobile" and x["prior_command"]]
    h["return_clock_only"]=[{k:x[k] for k in ("source","group","duration")} for x in observations
                              if not x["prior_command"]]
    h["sources"][str(path)]=digest(path)
    h["sources"][str(Path(__file__))]=digest(Path(__file__))
    return h


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("calibration",type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    info=enrich(args.calibration)
    write(args.out,info)
    print([(z["group"],z["source"],z["branch"]) for z in info["return_instructions"]])
