"""No requests. Project the language outputs onto matching old, actual observations.

Only exact public instruction matches. Nothing learned from the judge or the
future trajectory is fed to progress(). We have no closed roster certificate
in this archive. Exposed subjects are *not* the original task scope.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
import json
import re

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from research.flexed_v8.requirements import Goal,valid
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_language import ROOT,HISTORY,SLOTS,BASE


OUT=BASE/"cross-evidence-01"


def proposals():
    out={}
    reg=read(ROOT/"registration.json")
    for slot in SLOTS:
        f=ROOT/slot
        if not (f/"digests.json").exists():
            continue
        if any(digest(f/k)!=v for k,v in read(f/"digests.json").items()):
            raise ValueError("Changed language batch")
        r,=lines(f/"model_calls.jsonl")
        original=reg["inputs"][slot]
        if (r.get("input")!=original["payload"] or r["image_sha256"]
                or r["instructions_sha256"]!=original["prompt"]
                or r["model"]!="gpt-6.1-terra" or r["reasoning_effort"]!="medium"):
            raise ValueError("Changed text request")
        items=r["input"]["tasks"]
        draft=r.get("output") or {}
        jobs=draft.get("jobs") if isinstance(draft,dict) else None
        if (not isinstance(jobs,list) or len(jobs)!=len(items) or set(draft)!={"jobs"}
                or any(not isinstance(j,dict) or j.get("key")!=t["key"] for j,t in zip(jobs,items))):
            continue
        for job,task in zip(jobs,items):
            text=task["instruction"]
            if text in out:
                raise ValueError("Repeated request")
            try:
                goal=Goal.parse({k:v for k,v in job.items() if k!="key"},text)
            except ValueError:
                goal=None
            out[text]=goal
    return out


def binding(folder,request):
    data=request["input"]
    names=shown_ids(data)
    if (not data.get("current_image_id") or len(names)!=len(set(names))
            or any(not isinstance(name,str) or not re.fullmatch("[a-zA-Z0-9_-]+",name)
                   or not (folder/(name+".jpg")).is_file() for name in names)
            or [digest(folder/(name+".jpg")) for name in names]!=request["image_sha256"]):
        return set()
    return set(names)


def project(goal,receipts):
    """No offline scope. Only an admitted observation can add an object."""
    roster=[]
    observed=[]
    seen=set()
    groups=defaultdict(set)
    work=Counter()
    points=[]
    for index,rows in receipts:
        before=goal.progress(roster,observed)
        for name,field,value,pic in rows:
            if field not in goal.sensed or not valid(field,value):
                continue
            if name not in roster:
                roster.append(name)
            groups[pic].add(name)
            key=(name,field,value,pic)
            if key in seen:
                work["repeated_same_reply_fact_and_frame"]+=1
                continue
            seen.add(key)
            observed.append(key)
        now=goal.progress(roster,observed)
        if now.settled and not goal.target:
            raise ValueError("Artificially closed coverage")
        cleared=(set(before.pending)-set(now.pending))&(set(now.selected)|set(now.rejected))
        work["resolved_later"]+=len(cleared)
        points.append(dict(index=index,subjects=len(roster),accepted=len(observed),
                           positive=len(now.selected),negative=len(now.rejected),
                           pending=len(now.pending),conflicts=len(now.conflicts),closed=now.known_scope))
    end=goal.progress(roster,observed)
    work.update(bound_facts=len(observed),subjects=len(roster),selected=len(end.selected),
                excluded=len(end.rejected),unresolved=len(end.pending),
                conflicts=len(end.conflicts),complete=int(end.settled),
                shared_sources=sum(len(ids)>1 for ids in groups.values()),
                sources=len(groups))
    return dict(counts=dict(work),points=points,observed=observed)


def archive(folder,goal,task,calls):
    seen=Counter()
    receipts=[]
    steps=lines(folder/"decisions.jsonl")
    for n,r in enumerate(calls):
        data=r.get("input",{})
        out=r.get("output")
        if not data.get("current_image_id") or not isinstance(out,dict):
            continue
        seen["turns"]+=1
        if data.get("authorized_task")!=task:
            continue
        provided=binding(folder,r)
        if not provided:
            continue
        seen["files_verified"]+=1
        matches=[d for d in steps if d.get("image_id")==data["current_image_id"]
                 and d.get("decision")==out and not d.get("late_not_executed")]
        if len(matches)!=1:
            continue
        seen["applied"]+=1
        rows=[]
        for block in [out]+([out.get("report")] if (out.get("action") or {}).get("type")=="submit" else []):
            if not isinstance(block,dict) or not isinstance(block.get("records"),list):
                continue
            for item in block["records"]:
                if not isinstance(item,dict):
                    continue
                val=item.get("facts")
                name=item.get("object_id")
                pic=item.get("evidence_image_id")
                if (not isinstance(val,dict) or not isinstance(name,str) or not name.strip()
                        or not isinstance(pic,str) or pic not in provided):
                    seen["unbound_rows"]+=1
                    continue
                rows.extend((name,k,v,pic) for k,v in val.items())
        receipts.append((n+1,rows))
    result=project(goal,receipts)
    result["counts"].update(seen)
    return result


def check_prior(result,path):
    """Only *after* projection. Independent historical reviewer, no rescoring.

    Earlier coverage audited just its specified fields. Count coincidences,
    not relabeled success or a new visual quality guarantee.
    """
    if not path.exists():
        return None
    old=read(path)
    support=old.get("supported_by_frame",{})
    counted=set()
    for obj,k,v,pic in result["observed"]:
        if pic in support.get(obj,{}).get(k,[]):
            counted.add((obj,k,pic))
    shared=defaultdict(set)
    for obj,k,pic in counted:
        shared[pic].add(obj)
    return dict(report_correct=old.get("report_correct") is True,
                recorded_coverage=old.get("complete") is True,
                verified_subject_field_frame=len(counted),
                shared_sources=sum(len(ids)>1 for ids in shared.values()))


def run():
    approved={r["source"]:r for r in read(HISTORY/"inventory.json")["rows"]}
    plans=proposals()
    data=[]
    for kind in ("continuing","natural-pilot","existing-gpt-pilot","revision-study","flexed-v6"):
        for log in sorted((Path("outputs")/kind).rglob("model_calls.jsonl")):
            if "robot" not in log.parts:
                continue
            manifest=log.parents[2]/"manifest.json"
            if not manifest.is_file() or read(manifest).get("study_stage")!="development":
                continue
            h=digest(log)
            if h not in approved:
                continue
            old=approved.pop(h)
            calls=lines(log)
            task=calls[0]["input"]["authorized_task"]
            text=task.partition(" 报告中以 object_id")[0]
            row=dict(source=h,family=old["family"])
            if text not in plans:
                row.update(status="different-instruction")
            elif plans[text] is None:
                row.update(status="unsupported")
            else:
                result=archive(log.parent,plans[text],task,calls)
                review=check_prior(result,log.parents[2]/"clean_coverage.json")
                row.update(status="projected",review=review,counts=result["counts"],trace=result["points"])
            data.append(row)
    if approved:
        raise ValueError("Missing registered historical source")
    return data


def aggregate(data):
    included=[r for r in data if r["status"]=="projected"]
    review=[r["review"] for r in included if r["review"]]
    def total(rows):
        c=Counter()
        for r in rows:
            c.update(r)
        return dict(c)
    return dict(status=dict(Counter(r["status"] for r in data)),
                families=len({r["family"] for r in included}),counts=total(r["counts"] for r in included),
                with_facts=sum(bool(r["counts"]["bound_facts"]) for r in included),
                with_shared=sum(bool(r["counts"]["shared_sources"]) for r in included),
                with_later=sum(bool(r["counts"].get("resolved_later")) for r in included),
                with_disagreement=sum(bool(r["counts"]["conflicts"]) for r in included),
                reviewed=len(review),old_audit=total(review))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("mode",choices=("run","verify"))
    args=ap.parse_args()
    rows=run()
    summary=aggregate(rows)
    if args.mode=="run":
        OUT.mkdir()
        write(OUT/"trace.json",rows)
        write(OUT/"summary.json",summary)
    elif read(OUT/"trace.json")!=rows or read(OUT/"summary.json")!=summary:
        raise ValueError("Changed evidence")
    print(json.dumps(summary,indent=2))
