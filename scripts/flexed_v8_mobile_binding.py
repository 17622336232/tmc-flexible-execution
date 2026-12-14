"""A stronger reference using only exact evidence pointers from before return.

The original controller's report, failure, elapsed time and all files remain
untouched. On a temporary copy, change at most the image ID of each submitted
field. Never add a field, infer a value, or select a source by its grade.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil

from research.flexed_v8.mobile import Ledger
from research.flexed_v8.mobile_referee import single_record,score
from research.flexed_v8.referee import lines,read
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit


def binding(report,ledger,views):
    out=deepcopy(report)
    changes=[]
    if (not report or report.get("outcome")!="accepted" or not isinstance(report.get("records"),list)
            or ledger.conflict or ledger.violations):
        return out,changes
    for row in out["records"]:
        parsed=single_record(row,ledger.sites)
        if not parsed:
            continue
        name,value,old=parsed
        prior=single_record(ledger.rows.get(name),ledger.sites)
        if not prior or prior[:2]!=(name,value) or prior[2]==old:
            continue
        # An unrelated field, different cabinet or unknown attachment cannot
        # be excused as confusion between views of the same surface.
        if not all(views.get(k,{}).get("key")==name and views[k]["epoch"]==ledger.epoch
                   for k in (old,prior[2])):
            continue
        row["evidence_image_id"]=prior[2]
        changes.append(dict(field=name,old=old,source=prior[2]))
    return out,changes


def before_return(private,report):
    """Replay only controller-visible sources. No access to labels or masks."""
    robot=private/"robot"
    flight=lines(private/"flight/flight.jsonl")
    start=flight[0]
    stop=next((e["t"] for e in flight if e["event"]=="move_start"
               and (e["key"]=="H" or e["key"].startswith("home-leg-"))),None)
    if not stop:
        return deepcopy(report),[]
    ledger=Ledger(tuple(k for k in start["goals"] if k.startswith("S")),start["epoch"])
    bindings={m.stem:read(m) for m in robot.glob("onboard_*.json") if read(m)["received"]<=stop}
    for q in lines(robot/"model_calls.jsonl"):
        if q.get("error") or q.get("return_monotonic_seconds",float("inf"))>stop:
            break
        data=q["input"]
        ids=[v["image_id"] for v in data.get("recent_images",[])]
        if data.get("current_image_id"):
            ids.append(data["current_image_id"])
        if len(set(ids))!=len(ids) or len(ids)!=len(q["image_sha256"]):
            raise ValueError("Changed call")
        shown={}
        for name,sha in zip(ids,q["image_sha256"]):
            src=bindings[name]
            if (src["image_id"]!=name or src["sha256"]!=sha or digest(robot/(name+".jpg"))!=sha
                    or src["received"]>q["dispatched_monotonic_seconds"]):
                raise ValueError("Unknown evidence")
            shown[name]=src
        ledger.accept(q.get("output") or {},shown,q["return_monotonic_seconds"])
    return binding(report,ledger,bindings)


def test(ep,cfg):
    seals=read(ep/"digests.json")
    if any(digest(ep/k)!=h for k,h in seals.items()):
        raise ValueError("Unsealed inputs")
    result=read(ep/"result.json")
    before=result.get("report")
    alternative,changes=before_return(ep/"private",before)
    # Only after the candidate has been fixed can either version be scored.
    original=audit(ep,cfg)
    with TemporaryDirectory(prefix="flexed-binding-") as tmp:
        tmp=Path(tmp)
        shutil.copytree(ep/"private",tmp/"private")
        (tmp/"simulation/private").mkdir(parents=True)
        shutil.copy2(ep/"simulation/private/truth.json",tmp/"simulation/private/truth.json")
        shutil.copy2(ep/"masks.json",tmp/"masks.json")
        shutil.copy2(ep/"result.json",tmp/"result.json")
        if score(tmp,cfg)!=read(ep/"grade.json"):
            raise ValueError("Reference copy mismatch")
        if changes:
            result["report"]=alternative
            (tmp/"result.json").write_text(json.dumps(result,ensure_ascii=False))
        verdict=score(tmp,cfg)
    if original!=audit(ep,cfg):
        raise ValueError("Reference was altered")
    return dict(group=cfg["id"],method=ep.name,seals=digest(ep/"digests.json"),
                passed=original["passed"],failures=original["errors"],clock=original["elapsed_s"],
                restricted=original["restricted_s"],edits=changes,copy_passed=verdict["strict"],
                copy_failures=verdict["failures"],optimistic_time=verdict["restricted_s"])


def main():
    ap=ArgumentParser()
    ap.add_argument("groups",nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    rows=[]
    for group in args.groups:
        root=BASE/group
        cfg=read(root/"registration.json")["config"]
        for name in cfg["order"]:
            if not (root/name).exists():
                continue
            r=test(root/name,cfg)
            rows.append(r)
            if name=="original" or r["edits"]:
                print(group,name,r["passed"],len(r["edits"]),r["copy_passed"],round(r["optimistic_time"],2))
    write(args.out,dict(rows=rows,program=digest(Path(__file__)),
          scope="Unscored post-hoc attachment sensitivity. Zero time given to repairing source links, original charges unchanged. No new model or robot calls."))


if __name__=="__main__":
    main()
