"""Append-only controlled trials over a frozen finite input space."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from time import process_time
import json

from scripts.flexed_v8_capacity_history import digest,lines
from scripts.flexed_v8_stage_missions import run,STUDIES,PHASES
from scripts.flexed_v8_stage_baselines import execute,engine

LOCK="a9192e3ab2e8a9342721296bf7536c9df5d4d1ac157404c896319afb5f4812a0"
SHARED=("experience","generic","wait","serial","forward","prefetch")
PAPERS=tuple(a+"-"+t for a,t in product(("srdrone","typefly"),("reverse","group","single")))


def masks(collective=False,pressure=False):
    if pressure:
        # All rotations. At every count the test is invariant to a cyclic
        # renumbering and each site has identical marginal frequency.
        for k in range(int(collective),7):
            s="1"*k+"0"*(6-k)
            yield from sorted({s[i:]+s[:i] for i in range(6)})
    else:
        for bits in product("01",repeat=6):
            if not collective or "1" in bits:
                yield "".join(bits)


def schedule(layer):
    if digest(Path("docs/FLEXED_V8_SIX_PROTOCOL.md"))!=LOCK:
        raise ValueError("Changed experimental protocol")
    if layer not in ("primary","pressure","narrow"):
        raise ValueError("Unknown comparison")
    width=3 if layer=="narrow" else 4
    phases=[t for t in PHASES if t!="ordinary"] if layer=="pressure" else ["ordinary"]
    for j,(s,e,c) in enumerate(STUDIES):
        # Controls that are literally identical to a tested setting can
        # reuse its one event tape. No redundant trial and no extra vote.
        candidates=SHARED+(("independent",) if s=="equipment" else ())
        if layer=="primary":
            candidates+=tuple(a for a in PAPERS if not c or not a.endswith("-single"))
        else:
            candidates=tuple(a for a in candidates if a in
                             ("experience","wait","prefetch","independent","generic"))
        for i,(bits,t) in enumerate(product(masks(c,layer!="primary"),phases)):
            for k in range(len(candidates)):
                arm=candidates[(k+i+j)%len(candidates)]
                yield s,e,c,width,arm,bits,t


KEY=("scene","early","collective","width","arm","mask","profile")


def key(v):
    return tuple(v[k] for k in KEY)


def cell(case,interp):
    s,e,c,width,arm,mask,profile=case
    start=process_time()
    try:
        if arm in PAPERS:
            row=execute(s,e,c,width,width,arm,mask,profile,interp)
        else:
            row=run(s,e,c,width,width,arm,mask,profile,mix=True)
        if not row["complete"]:
            row.setdefault("reason","incomplete")
    except (AssertionError,KeyError,TypeError,ValueError,RuntimeError,TimeoutError) as ex:
        row=dict(complete=False,reason=type(ex).__name__,detail=str(ex)[:220])
    row.update(engine_ms=1000*(process_time()-start))
    row.update(zip(KEY,case))
    return row


def check(layer,rows,done=False):
    order=list(schedule(layer))
    if len(set(order))!=len(order) or [key(r) for r in rows]!=order[:len(rows)] or done and len(rows)!=len(order):
        raise ValueError("Missing, repeated or reordered case")
    return order[len(rows):]


INITIAL="4fac083c3444ff45b917938bef542374847882dade967012d9864b8cde755c61"


def recovered(layer,source):
    if not source:
        return {}
    if layer!="primary" or digest(source)!=INITIAL:
        raise ValueError("Only the recorded pre-launch XML incompatibility can be continued")
    rows=lines(source)
    check(layer,rows)
    used={}
    for v in rows:
        if v["complete"]:
            used[key(v)]=v
        elif (v["reason"]!="TypeError" or "xml.etree.ElementTree.Element" not in v["detail"]
                or v["arm"] not in PAPERS or "elapsed" in v):
            raise ValueError("Cannot replace a started mission")
    if len(used)!=16 or len(rows)!=29:
        raise ValueError("Inconsistent placement of pre-launch failures")
    return used


def launch(layer,path,*,resume,source=None):
    rows=lines(path) if resume else []
    keep=recovered(layer,source)
    todo=check(layer,rows)
    print("registered",len(todo)+len(rows),"sealed",len(rows),"pending",len(todo),flush=True)
    if not todo:
        return
    proc=engine() if layer=="primary" else None
    try:
        with path.open("a" if resume else "x") as out:
            errors=Counter()
            for i,k in enumerate(todo,1):
                r=dict(keep[k],source="initial") if k in keep else cell(k,proc)
                print(json.dumps(r,allow_nan=False),file=out,flush=True)
                if not r["complete"]:
                    errors[r["arm"],r["reason"]]+=1
                if i%400==0 or i==len(todo):
                    print(i,"failed",errors,"latest",k,flush=True)
                if any(n>=3 for n in errors.values()):
                    raise RuntimeError("Repeated failure. Keep the record and diagnose")
    finally:
        if proc is not None:
            proc.close()
    check(layer,lines(path),True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("layer")
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--source",type=Path)
    args=p.parse_args()
    launch(args.layer,args.path,resume=args.resume,source=args.source)
