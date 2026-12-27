"""Change only the mapping from bootstrap indices to whole layouts."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
from research.flexed_v8 import conditional_choice as core
from research.flexed_v8.experience import windows
from scripts.flexed_v8_approach_choice import selected,pending,work,SELECTOR,trial,compact,event,digest,lines

SEAL="e39ff58f5a9efcc10e8de77ed81f9ea38a2ee91f09be68e3d84feab56d88d60f"


class AtWindow(Exception):
    """Stop before the fourth reply or a departure."""


def snapshot(key):
    role,n,m,f,t,i=key
    hold=[]
    def take(p,f,l,frame,schema,costs,opt,age,allowed,*,stored=(),until=None,remote=None):
        args=(p,dict(f),l,frame,schema,costs,dict(opt),age,tuple(allowed))
        if not stored and pending(p,f,l,frame,stored,remote):
            hold.append(args)
            raise AtWindow()
        return SELECTOR(*args,stored=stored,until=until,remote=remote)
    with patch.object(work,"select",take):
        try:
            if role=="ordinary":
                trial((n,m,f,t,"flexed"),None)
            else:
                compact.execute((n,m,t,i,"flexed"),None)
        except AtWindow:
            args,=hold
            return args
    raise ValueError("No such decision")


def labellings(blocks):
    labels=tuple(sorted(set(blocks)))
    seen=set()
    for i in range(9):
        swap=labels[i:]+labels[:i] if i<8 else labels[::-1]
        if swap not in seen:
            seen.add(swap)
            yield i,dict(zip(labels,swap))


def rename(samples,mapping,**opt):
    keys={r.key:r for r in samples}
    if (len(keys)!=len(samples) or not set(s.block for s in samples)<=set(mapping)
            or set(mapping)!=set(mapping.values())):
        raise ValueError("Non-bijective transformation")
    parts=windows([replace(v,block=mapping[v.block]) for v in samples],**opt)
    return {g:[keys[r.key] for r in rows] for g,rows in parts.items()}


def evaluate(args,mapping=None,**options):
    samples=[]
    def rotated(rows,**opt):
        samples.append(rows)
        return windows(rows,**opt) if mapping is None else rename(rows,mapping,**opt)
    base=list(args)
    base[6]=dict(args[6],**options)
    with patch.object(core,"windows",rotated):
        decision=SELECTOR(*base)
    if not samples:
        raise ValueError("Missing price panel")
    return decision,samples[0]


def record(v,i):
    priced=v.get("scores",{})
    return dict(index=i,selected=v["selected"],why=v["why"],ms=v["compute_s"]*1000,
           limited=any(s.get("excluded") in ("calculation-limit","quote-window-ended") for s in priced.values())
                        or v["why"]=="calculation-limit",
           support=v.get("blocks",0),change=v.get("count_update"),rate=v.get("rate_update"),
           scores={k:[s.get(f) for f in ("gain_s","risk_delta","accepted","excluded")] for k,s in priced.items()})


def probe(key,**options):
    args=snapshot(key)
    point=next(z for z in selected()[key]["decisions_live"] if event(z))
    if args[1]!=point["seen"] or args[3].at!=point["at"]:
        raise ValueError("Unequal observations")
    primary,rows=evaluate(args,**options)
    items=[record(primary,0)]
    for i,transform in labellings(s.block for s in rows):
        if i:
            other,bank=evaluate(args,transform,**options)
            if bank!=rows or other["alternatives"]!=primary["alternatives"]:
                raise ValueError("Uncontrolled change")
            items.append(record(other,i))
    masses=Counter()
    for s in rows:
        masses[s.block]+=s.weight
    return dict(key=key,blocks=len(masses),unequal=max(masses.values())-min(masses.values())>1.e-9,
            age=args[7],seen=args[1],status=Counter(s.status for s in rows),original=point["selected"],
            reactions=items)


def run(path,options,resume):
    if digest(Path("docs/FLEXED_V8_PENDING_ORDER.md"))!=SEAL:
        raise ValueError("Different protocol")
    agenda=list(selected())
    old=lines(path) if resume else []
    if [tuple(r["key"]) for r in old]!=agenda[:len(old)] or any(r["options"]!=options for r in old):
        raise ValueError("Different prefix")
    path.parent.mkdir(exist_ok=True,parents=True)
    if len(old)<len(agenda):
        with path.open("a" if resume else "x") as out:
            for key in agenda[len(old):]:
                print(json.dumps(dict(probe(key,**options),options=options),allow_nan=False),file=out,flush=True)
    data=lines(path)
    print(len(data),digest(path),"limited",sum(x["limited"] for r in data for x in r["reactions"]))
    print(Counter((r["key"][0],r["key"][1],len({x["selected"] for x in r["reactions"]})>1,
                    r["original"]!=r["reactions"][0]["selected"]) for r in data))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    run(a.path,{},a.resume)
