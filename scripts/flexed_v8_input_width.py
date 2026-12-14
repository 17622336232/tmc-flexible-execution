"""Validate the projected native image count against later actual dispatches.

Use only the previous request's already present observation history and
the first close-up ready BEFORE choosing whether to send it alone. The
request to check against is opened only after the prediction.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from research.flexed_v8.attachments import ordinary_width
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_packet_replay import verified
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_prefix_clock import branch


def accepted(ep):
    check=verified(ep)
    if not (ep/"private/robot/scheduler.jsonl").exists():
        return []
    events=lines(check("private/robot/scheduler.jsonl"))
    choices=[e for e in events if e["event"]=="detail-choice"]
    if not choices:
        return []
    tape=lines(check("private/robot/model_calls.jsonl"))
    rows=[]
    for e in choices:
        i=e["step"]
        row=dict(block=ep.parent.name,arm=ep.name,seal=digest(ep/"digests.json"),index=i,
                 choice=e["selected"],reason=e["why"],fields=len(e["pending"]))
        rows.append(row)
        if i<2 or i>len(tape):
            row.update(excluded="no-dispatch")
            continue
        if e["selected"]!="single":
            row.update(excluded="unknown-alternate")
            continue
        previous=tape[i-2]
        source=e["first"]
        frame=read(check("private/flight/"+source+".json"))
        if (previous["return_monotonic_seconds"]>e["t"] or frame["received"]>e["t"]
                or frame["key"]!=e["at"] or frame["sha256"]!=digest(check("private/flight/"+source+".jpg"))):
            raise ValueError("Unverified inputs at decision time")
        predicted=ordinary_width(previous["input"].get("view_history"),frame)
        q=tape[i-1]
        fields=q["input"]
        identity=fields["current_image_id"]
        actual=read(check("private/robot/"+identity+".json"))
        if e["t"]>q["dispatched_monotonic_seconds"]:
            raise ValueError("Decision after dispatch")
        if (actual["exposure"]!=source or fields["geometry"]["station"]!=e["at"]
                or any(fields.get(k) for k in ("pending_details","pending_surveys","pending_recheck"))):
            row.update(excluded="different-request")
            continue
        if actual["sha256"]!=q["image_sha256"][-1] or actual["sha256"]!=frame["sha256"]:
            raise ValueError("Mismatched actual question")
        if "single_images" in e and predicted!=e["single_images"]:
            raise ValueError("Dispatch context disagrees with its earlier prediction")
        row.update(previous=3,predicted=predicted,issued=len(q["image_sha256"]))
    return rows


def study():
    rows=[]
    for block in (["row-dev%02d"%i for i in range(1,21)]+["row-pressure%02d"%i for i in range(1,7)]):
        base=BASE/block
        for arm in read(base/"registration.json")["config"]["order"]:
            ep=base/arm
            if (ep/"digests.json").exists():
                rows.extend(accepted(ep))
            elif ep.exists() or block!="row-dev01":
                raise ValueError("Unsealed archive")
    cohort=BASE/"row-pressure06"
    replay=[branch(cohort/q,settings=dict(match_image_width=True))
            for q in read(cohort/"registration.json")["config"]["order"]]
    return dict(program=digest(Path(__file__)),opportunities=rows,replay=replay,
        scope="Count check only. A changed request is excluded. Do not invent its alternative image list, "
              "service duration or answer. Replays compare identical non-clock inputs and evidence.")


if __name__=="__main__":
    arg=ArgumentParser()
    arg.add_argument("--out",type=Path,required=True)
    args=arg.parse_args()
    x=study()
    write(args.out,x)
    print(Counter((v.get("excluded"),v.get("predicted"),v.get("issued")) for v in x["opportunities"]))
    for r in x["replay"]:
        print(r["original"],r["supported"],r["calls"],r["choices"][-1] if r["choices"] else "-")
