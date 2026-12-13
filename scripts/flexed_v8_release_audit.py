"""Can an already-offered, newly released inspection replace the next planning turn?

The second pass reads the next reply only after sealing the previous decision.
No future response, image or time is available to the candidate generator.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import isclose
from pathlib import Path
from research.flexed_v8.evidence import Photo,Ledger,inspect_contract,heading,proposals
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write


from research.flexed_v8.release import propose


def audit_prefix(task,folder,up_to,records,epoch):
    degrees=records[0]["input"].get("scene_conditions",{}).get("view_degrees",90)
    contract=inspect_contract(task,degrees)
    if contract is None:
        return None
    ledger=Ledger(contract,epoch)
    for row in records[:up_to+1]:
        if "output" not in row or row.get("input",{}).get("authorized_task")!=task:
            return None
        sent=row["dispatched_monotonic_seconds"]
        m=row["input"]
        anchor=m["view_history"][0]["yaw"]
        inputs=[v["image_id"] for v in m["recent_images"]]+[m["current_image_id"]]
        frames=[]
        for key,sig in zip(inputs,row["image_sha256"]):
            p=folder/(key+".jpg")
            v=read(p.with_suffix(".json"))
            if digest(p)!=sig or v["sha256"]!=sig:
                raise ValueError("Changed RGB")
            frames.append(Photo(key,heading(v["yaw"],anchor,degrees),sig,v["ros_stamp"],epoch))
        if len(frames)!=len(inputs):
            return None
        prior=set(ledger.offers)
        before=set(ledger.facts)
        bound=ledger.bind(frames,sent,epoch)
        returned=ledger.accept(bound,row["output"],row["return_monotonic_seconds"],epoch)
    if (row["output"].get("action") or {}).get("type")!="record":
        return None
    view=frames[-1].view
    # The actual pose when an in-flight action has already moved the body
    # cannot be replaced by the stale camera pose at send time.
    for action in lines(folder/"physical.jsonl"):
        if action["kind"]=="move" and action["start"]<row["return_monotonic_seconds"] and action["end"]>sent:
            return dict(proposal=None,why="intervening-action",prior_offers=len(prior))
    p=propose(ledger,row["output"],view,prior,set(returned)-before)
    return dict(proposal=p,why="newly-released" if p else "no-verified-handoff",
                prior_offers=len(prior),clock=row["return_monotonic_seconds"],view=view,
                image=frames[-1].digest,target=sorted(ledger.facts))


def run(root,out):
    reg=read(root/"registration.json")
    out.mkdir(parents=True,exist_ok=False)
    decisions=[]
    for case in reg["config"]["cases"]:
        for method in case["order"]:
            if method not in ("flexed","common","original"):
                continue
            ep=root/case["id"]/method
            if not (ep/"grade.json").exists():
                continue
            f=ep/"private/robot/model_calls.jsonl"
            rows=lines(f)
            for i in range(len(rows)):
                val=audit_prefix(case["instruction"],f.parent,i,rows[:i+1],ep.as_posix())
                if val is None:
                    continue
                decisions.append(dict(task=case["id"],method=method,index=i,**val))
    write(out/"sealed.json",decisions)
    report=[]
    training=[]
    for val in decisions:
        if val["why"]=="intervening-action":
            continue
        f=root/val["task"]/val["method"]/"private/robot/model_calls.jsonl"
        rows=lines(f)
        i=val["index"]+1
        if i>=len(rows):
            report.append(dict(**val,settled=False))
            continue
        next_row=rows[i]
        next_reply=next_row.get("output") or {}
        action=next_reply.get("action") or {}
        view=heading(action.get("goal",{}).get("yaw",0),next_row["input"]["view_history"][0]["yaw"],
                     next_row["input"].get("scene_conditions",{}).get("view_degrees",90))
        unchanged=next_row["image_sha256"][-1]==val["image"]
        pure=(unchanged and action.get("type")=="move" and not next_reply.get("records")
              and not next_reply.get("report") and bool(view))
        seconds=next_row["return_monotonic_seconds"]-next_row["dispatched_monotonic_seconds"]
        verified=bool(pure and val["proposal"] and val["proposal"]["view"]==view)
        report.append(dict(**val,settled=True,same_photo=unchanged,move_only=pure,matched=verified,
                           service_s=seconds,actual_next_view=view))
        if val["proposal"]:
            # Retain all qualifying histories, including disagreements and failures.
            training.append(dict(source=val["task"],method=val["method"],matched=verified,seconds=seconds))
    results=dict(new_sends=0,decisions_digest=digest(out/"sealed.json"),rows=report,training=training,
                 meaning="Shadow decision, not a cancelled send or a new task score.")
    write(out/"summary.json",results)
    print("record decisions",len(decisions),"qualifying",len(training),"matched",sum(r["matched"] for r in training))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    run(args.root,args.out)
