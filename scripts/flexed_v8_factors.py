"""One intervention at a time. Do not reinterpret the bundled ablations."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import json

from research.flexed_v8.pending_controls import POLICIES
from scripts.flexed_v8_integrated_trials import (parameters,identity,trial,lines,digest,jobs)
from scripts.flexed_v8_integrated import save

FIRST="219cfc1de7279c46c5427601a6f54bbf1080809542de7ed685892f1aefc1a850"
CONTRACT="b2eb9a06b7f822ad568d130276f889b19c23035ea786679947270857056f3ccb"
FACTORS=dict(immediate=dict(keep_pending_order=True),committed=dict(keep_released_order=True),
             both=dict(keep_pending_order=True,keep_released_order=True))
FACTORS.update({label:dict(fixed_pending=label) for label in POLICIES})


def adapt(table):
    result={}
    for n,(cfg,menu,offer,calendar,stops,papers) in table.items():
        old=menu["flexed"]
        prepared={}
        for label,option in FACTORS.items():
            flags=dict(old.settings["policy"],**option)
            if (flags.get("disable_experience") or flags.get("disable_defer") or
                  flags.get("disable_grouping") or flags.get("disable_forward") or
                  flags.get("disable_material")):
                raise ValueError("Changed the other execution choices")
            prepared[label]=replace(old,settings=dict(old.settings,policy=flags))
        result[n]=cfg,prepared,offer,calendar,stops,papers
    return result


def agenda():
    names=tuple(FACTORS)
    keys=[q[:-1] for q in jobs() if q[-1]=="flexed"]
    if len(keys)!=490:
        raise ValueError("Different scenario support")
    for j,position in enumerate(keys):
        for i in range(len(names)):
            yield position+(names[(j+i)%len(names)],)


def reference(path):
    if digest(Path("docs/FLEXED_V8_FACTOR_PROTOCOL.md"))!=CONTRACT or digest(path)!=FIRST:
        raise ValueError("Expected the signed comparison and its original cells")
    return lines(path)


def execute(anchor,path,resume):
    reference(anchor)
    table=adapt(parameters())
    schedule=list(agenda())
    old=lines(path) if resume else []
    if [identity(r) for r in old]!=schedule[:len(old)]:
        raise ValueError("Changed treatment order")
    print("registered",len(schedule),"observed",len(old),flush=True)
    if len(schedule)>len(old):
        with path.open("a" if resume else "x") as f:
            for j,job in enumerate(schedule[len(old):],1+len(old)):
                r=trial(job,None,table=table)
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
                if not j%500:
                    print("checked",j,flush=True)
    data=lines(path)
    print(digest(path),Counter((v["arm"],v["complete"]) for v in data))
    print("limits",sum(v.get("clipped",0) for v in data),
         Counter(v.get("reason") for v in data if not v["complete"]).most_common(6))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("grid",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    execute(a.grid,a.output,a.resume)
