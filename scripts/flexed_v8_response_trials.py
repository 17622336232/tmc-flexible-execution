"""Complete the registered two-positive placements and the one changed prefix."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from time import process_time
import json

from scripts.flexed_v8_stage_recourse import LOCK,approve
from scripts.flexed_v8_six_trials import KEY,key,check,lines,digest,run,PHASES,masks
from scripts.flexed_v8_six_results import FILES,save,verify

PRIOR=("experience","generic","wait","prefetch","independent")
NEW=("continuation","shift","enumerate")


def registered():
    if digest(Path("docs/FLEXED_V8_CONTINUATION_PROTOCOL.md"))!=LOCK:
        raise ValueError("Unregistered intervention")
    # 15 matched positions for both permissions. All four unseen suffixes
    # at the only altered information set (1110 with advance access).
    for i,(early,bits,phase) in enumerate(product((False,True),masks(),PHASES)):
        if bits.count("1")!=2 and not (early and bits.startswith("1110")):
            continue
        settings=PRIOR+NEW
        for j in range(len(settings)):
            yield ("equipment",early,False,4,settings[(j+i)%len(settings)],bits,phase)


def archive(root):
    keep={}
    active=set(registered())
    for name in ("primary02","pressure01"):
        path=root/(name+".jsonl")
        if digest(path)!=FILES[name]:
            raise ValueError("Changed historical endpoint")
        old=lines(path)
        check(name[:-2],old,True)
        for v in old:
            if key(v) in active:
                if key(v) in keep:
                    raise ValueError("Duplicated anchor")
                keep[key(v)]=dict(v,source=name)
    return keep


def trial(case):
    s,e,c,w,arm,bits,t=case
    start=process_time()
    def amend(settings):
        settings["staged"]=approve(settings["staged"],arm)
    try:
        r=run(s,e,c,w,w,"experience" if arm in NEW else arm,bits,t,mix=True,edit=amend if arm in NEW else None)
    except (AssertionError,KeyError,TypeError,ValueError,RuntimeError,TimeoutError) as ex:
        r=dict(complete=False,reason=type(ex).__name__,detail=str(ex)[:180])
    r.update(engine_ms=(process_time()-start)*1000,source="new")
    r.update(zip(KEY,case))
    return r


def execute(path,resume):
    order=list(registered())
    done=lines(path) if resume else []
    if [key(q) for q in done]!=order[:len(done)] or len(set(order))!=len(order):
        raise ValueError("Checkpoint order changed")
    keep=archive(path.parent)
    print("positions",len(order),"retained",len(keep),"start",len(done),flush=True)
    if len(order)==len(done):
        return
    with path.open("a" if resume else "x") as f:
        for i,case in enumerate(order[len(done):],len(done)+1):
            r=keep[case] if case in keep else trial(case)
            print(json.dumps(r,allow_nan=False),file=f,flush=True)
            if i%200==0 or not r.get("complete"):
                print(i,r.get("reason","ok"),flush=True)


def process(path):
    rows=lines(path)
    if [key(r) for r in rows]!=list(registered()):
        raise ValueError("Incomplete panel")
    keep=archive(path.parent)
    by=defaultdict(dict)
    groups=defaultdict(list)
    seen={}
    for r in rows:
        if (key(r) in keep and r!=keep[key(r)]) or (key(r) not in keep and r["source"]!="new"):
            raise ValueError("Edited trial")
        ok=r["complete"]
        bits,e,t,arm=(r[k] for k in ("mask","early","profile","arm"))
        if ok:
            verify(dict(r,clipped=0,layer="pressure"),{})
            for i,step in enumerate(r["policy"][:2]):
                if r.get("clipped"):
                    continue
                k=e,t,arm,i,json.dumps(step[1])
                if seen.setdefault(k,step)!=step:
                    raise ValueError("Noncausal dispatch")
        by[e,bits,t][arm]=r
        groups[bits.count("1")==2,e,t,arm].append(r)
    details=[]
    for (e,b,t),batch in by.items():
        a,p=batch["shift"],batch["enumerate"]
        def same(x,y):
            return x["complete"] and y["complete"] and all(x[k]==y[k] for k in ("legs","asked","stages","policy"))
        if not same(a,p) and not any(v.get("clipped") for v in (a,p)):
            print("enumeration mismatch",e,b,t)
        def dec(r):
            return r["policy"][1][2] if len(r.get("policy",()))>1 else "no-window"
        details.append(dict(early=e,mask=b,profile=t,earlier=dec(batch["experience"]),new=dec(a),
            same_generic=same(a,p),same_continuation=same(batch["experience"],batch["continuation"]),
            **{k:v["elapsed"] if v["complete"] else 720. for k,v in batch.items()}))
    totals=[]
    for (two,e,t,arm),sub in groups.items():
        valid=[r for r in sub if r["complete"]]
        def avg(k):
            return mean(q[k] for q in valid) if valid else None
        totals.append(dict(cohort="two" if two else "1110",early=e,profile=t,arm=arm,
            trials=len(sub),passed=len(valid),old=sum(r["source"]!="new" for r in sub),
            capped=mean(r["elapsed"] if r["complete"] else 720. for r in sub),
            wait=avg("wait"),calls=avg("calls"),travel=avg("travel"),cpu_ms=avg("cpu_ms"),
            peak_ms=max((r["peak_ms"] for r in valid),default=None),adopted=sum(r["used"] for r in valid),
            extra=sum(r["early_shots"]-r["used"] for r in valid),expired=sum(r["clipped"] for r in valid)))
    print("sha256",digest(path),"failures",sum(not r["complete"] for r in rows),"grouped",len(seen))
    print("equivalent",sum(r["same_generic"] for r in details),sum(r["same_continuation"] for r in details))
    save(path.with_suffix(""),"PLACEMENTS",details)
    save(path.with_suffix(""),"SUMMARY",totals)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--read",action="store_true")
    opt=parser.parse_args()
    if not opt.read:
        execute(opt.path,opt.resume)
    process(opt.path)
