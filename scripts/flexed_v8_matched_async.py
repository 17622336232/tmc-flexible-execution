"""Keep the same plan source, give both variants all V8 overlap abilities."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from scripts import flexed_v8_independent_work as prior
from scripts.flexed_v8_independent_work import same,trials,first,save,compare
from scripts.flexed_v8_compare_checks import check
from scripts.flexed_v8_reverse_control import tree_order

LOCK="b855aceabc50ff7e806fc062aa1e38fc74b73bd6968c750cc1f4c4fdf4b4308e"
ARCHIVE="22036b16bb638ab1363d61e1183ef2e0cc9cb6325fc821a6fbc499ac05289713"


def basis():
    ordered=first.HOME/"ind01.jsonl"
    if first.digest(ordered)!=ARCHIVE or first.digest(Path("docs/FLEXED_V8_MATCHED_ASYNC.md"))!=LOCK:
        raise ValueError("Modified diagnostic")
    locked,approved,peers,tag=prior.setup()
    ref=first.lines(ordered)
    if (len(ref)!=230 or any(x["build"]!=tag for x in ref) or
            [trials.identity(x)[:-1] for x in ref]!=[trials.identity(x)[:-1] for x in locked
                                                     if x["task"] in approved]):
        raise ValueError("Missing eligible plan")
    key=sha256((LOCK+ARCHIVE+tag+first.digest(Path(__file__))).encode()).hexdigest()
    return ref,[x for x in peers if x["task"] in approved and x["arm"]=="reverse-srdrone"],key


def perform(proposal):
    n=proposal["task"]
    t=perf_counter()
    cfg,m,c,s,tree,opening,contract,k=same.load(80,n)
    modified=tree_order(tree)
    old=same.bridge.batch_contract(tree)
    new=same.bridge.batch_contract(modified) if modified is not None else None
    if (not old or not new or new[0]!=old[0] or set(new[1])!=set(old[1]) or not contract.independent_follow
           or not m["flexed"].settings["policy"]["retain_explicit"]):
        raise ValueError("Different measurement contract")
    seconds=perf_counter()-t
    def reverse(cut,which):
        if cut!=80 or n!=which:
            raise ValueError("Wrong comparison")
        return cfg,m,c,s,modified,opening,contract,k
    with patch.object(same,"load",reverse):
        row=same.row((80,trials.identity(proposal),"augmented"))
    if row["complete"]:
        row.update(elapsed=row["elapsed"]+seconds,cpu_ms=row["cpu_ms"]+seconds*1000)
        if row["adapt_s"]+seconds>.04 or row["elapsed"]>720.:
            row.update(complete=False,reason="conversion-overrun")
    return dict(row,arm="reverse-plus",variant="reverse-plus",change=prior.validate(row,proposal))


def run(path):
    start=perf_counter()
    ref,_,key=basis()
    begin=perf_counter()
    with path.open("x") as f:
        for r in ref:
            print(json.dumps(dict(perform(r),signature=key),allow_nan=False),file=f,flush=True)
    same.checked_write(Path(str(path)+".times"),dict(hash=first.digest(path),build=key,
           positions=len(ref),elapsed_s=perf_counter()-start,setup_s=begin-start,requests=0))


def assess(path,prefix):
    ref,baseline,key=basis()
    rows=first.lines(path)
    meta,=first.lines(Path(str(path)+".times"))
    if (first.digest(path)!=meta["hash"] or meta["build"]!=key or len(rows)!=len(ref)
            or any(x["signature"]!=key or x["actual_requests"] for x in rows)):
        raise ValueError("Different evaluation")
    index={trials.identity(x)[:-1]:x for x in baseline}
    c=Counter()
    for a,b in zip(rows,ref):
        if trials.identity(a)[:-1]!=trials.identity(b)[:-1]:
            raise ValueError("Mismatched condition")
        x=index[trials.identity(b)[:-1]]
        if a["complete"] and (a["observed"]!=x["observed"] or a["calls"]!=x["calls"]):
            raise ValueError("Reversed plan did not retain its question schedule")
        c[a["task"],prior.validate(a,b),same.match(a,b)]+=1
    inspected=check(rows,15)
    results=[]
    for v in compare(ref+rows+baseline,modes=("flexed","reverse-plus","reverse-srdrone"),
                     reverse=(),treatments={}):
        if v["weight"]=="design":
            results.append(dict(v,arm="independent-follow" if v["arm"]=="flexed" else v["arm"]))
            if v["clock"]=="all":
                print(v["task"],results[-1]["arm"],round(v["total_s"],3),v["delivered"],
                      v["clipped"],round(v["wait"],3))
    print(c,meta)
    save(prefix,"STUDY",results)
    save(prefix,"CHECKS",inspected)
    save(prefix,"SAME",[dict(task=n,order=q,implementation=z,cases=w) for (n,q,z),w in c.items()])
    save(prefix,"TIME",[meta])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("--read",type=Path)
    args=p.parse_args()
    if args.read:
        assess(args.file,args.read)
    else:
        run(args.file)
