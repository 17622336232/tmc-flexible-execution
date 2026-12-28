"""Full rather than endpoint-only cost of ordering already grouped duties."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from research.flexed_v8 import paired_choice
from scripts import flexed_v8_matched_async as previous
from scripts import flexed_v8_return_plan as policy
from scripts.flexed_v8_matched_async import prior,trials,first,save,check,compare,same

TERMS=Path("docs/FLEXED_V8_ROUND_TRIP.md")
LOCK="e0153e5ce78e38a40eef550e1302bf703f4eaaa8b7e75c62616d67d5959a0804"
REVERSED="407479717e752157964ce01411a64f9290ef67f0e2fba81cffee0567edf31a12"
LABELS=("flexed","dynamic","reverse-plus","reverse-srdrone","srdrone","typefly")


def support():
    path=first.HOME/"async01.jsonl"
    if first.digest(TERMS)!=LOCK or first.digest(path)!=REVERSED:
        raise ValueError("Changed timing commitment")
    dynamic,back,tag=previous.basis()
    existing=first.lines(path)
    if any(x["signature"]!=tag for x in existing):
        raise ValueError("Changed strong control")
    A=first.lines(prior.BASE)
    keys={trials.identity(v)[:-1] for v in dynamic}
    locked=[v for v in A if v["cut"]==80 and v["variant"]=="augmented" and
            trials.identity(v)[:-1] in keys]
    if len(locked)!=len(dynamic):
        raise ValueError("Different conditions")
    named=[dict(v,arm="dynamic") for v in dynamic]
    raw=[r for r in same.prior.context(80)[1] if r["arm"] in ("srdrone","typefly")
          and trials.identity(r)[:-1] in keys]
    control=existing+named+back+raw
    if len({trials.identity(r) for r in control})!=len(control) or len(control)!=5*len(dynamic):
        raise ValueError("Incomplete controls")
    version=sha256("".join((LOCK,REVERSED,tag,first.digest(Path(__file__)),
                          first.digest(Path(policy.__file__)))).encode()).hexdigest()
    return locked,control,version


def trial(v,fn):
    history=[]
    def quote(*args,**options):
        q=fn(*args,**options)
        history.append((q["why"],q.get("changed"),q.get("return_pricing")))
        return q
    with patch.object(paired_choice,"first_batch",quote):
        item=prior.evaluate(v)
    if len(history)!=1 or item["actual_requests"]:
        raise ValueError("Unaccounted decision")
    return dict(item,return_plan=history[0],variant="return")


def run(path):
    start=perf_counter()
    locked,_,tag=support()
    loaded=perf_counter()
    with path.open("x") as f:
        for v in locked:
            print(json.dumps(dict(trial(v,policy.select),tag=tag),allow_nan=False),file=f,flush=True)
    same.checked_write(Path(str(path)+".times"),dict(hash=first.digest(path),build=tag,positions=len(locked),
          elapsed_s=perf_counter()-start,setup_s=loaded-start,requests=0))


def compare_to(rows,peers,dest):
    stats=[]
    choices=Counter()
    index={trials.identity(r):r for r in peers}
    for x in rows:
        active=trials.identity(x)[:-1]
        change=prior.validate(x,index[active+("reverse-plus",)])
        w=next((v["selected"] for v in x["decisions_live"] if v["step"]==2
                 and v["stage"]=="pending"),"W")
        reason,altered,detail=x["return_plan"]
        info=detail or {}
        prices=info.get("value",{})
        choices[x["task"],reason,altered,info.get("held"),prices.get("gain_s"),
                prices.get("risk_delta"),w,change,x["complete"]]+=1
    for v in compare(rows+peers,modes=LABELS,reverse=(),treatments={}):
        if v["weight"]=="design":
            stats.append(dict(v,arm="before-receipt" if v["arm"]=="flexed" else v["arm"]))
            if v["clock"]=="all" and not v["task"]:
                print(stats[-1]["arm"],v["delivered"],round(v["total_s"],3),v["clipped"])
    attrs=("task","reason","changed","hold","gain","risk","pending_action","versus_reverse","accepted")
    save(dest,"DECISIONS",[dict(zip(attrs,c),cases=n) for c,n in choices.items()])
    save(dest,"PERFORMANCE",stats)


def report(path,dest):
    fixed,refs,key=support()
    rows=first.lines(path)
    meta,=first.lines(Path(str(path)+".times"))
    if (meta["hash"]!=first.digest(path) or meta["build"]!=key or any(x["tag"]!=key for x in rows)
        or [trials.identity(x) for x in rows]!=[trials.identity(x) for x in fixed]):
        raise ValueError("Different proposal")
    print(Counter(x["return_plan"][0] for x in rows))
    save(dest,"CONSISTENCY",check(rows,15))
    save(dest,"COST",[meta])
    compare_to(rows,refs,dest)


if __name__=="__main__":
    pp=ArgumentParser()
    pp.add_argument("file",type=Path)
    pp.add_argument("--read",type=Path)
    opts=pp.parse_args()
    if opts.read:
        report(opts.file,opts.read)
    else:
        run(opts.file)
