"""Intervene on returned fields only, not on permissions or undisclosed labels."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

from scripts.flexed_v8_revisit_missions import ARMS,TASKS,trial,engine,digest,lines,save

LOCK="200868f7957c6f618b1b43c6a55eb6f897ea281323bc8f4cb9abc9611fcbf15e"
METHODS=ARMS+("poll","pose")


def scheduled():
    for n,k in TASKS:
        for fault in ("incoming","renewal","twice","slots"):
            for arm in METHODS:
                yield (n,k,"side","steady",arm),fault
        for nudge in ("side","terminal"):
            for arm in ("poll","pose"):
                yield (n,k,nudge,"steady",arm),None


def verify(rows):
    if len(rows)!=len(list(scheduled())):
        raise ValueError("Incomplete schedule")
    keys={}
    counts=Counter()
    for (job,f),row in zip(scheduled(),rows):
        if (tuple(row[q] for q in ("block","form","event","phase","method"))!=job or
                row["fault"]!=f or row["stale"] or row["calls"]>row["slots"] or
                row["written"]>row["effective"] or row["effective"]>row["observed"]):
            raise ValueError("Clock, authority or settings mismatch")
        keys[job,f]=row
        counts[f,row["target_omissions"],row["engine_accept"],row["strict"]]+=1
    for k,r in keys.items():
        job,f=k
        if not f or job[-1]!="experience":
            continue
        q=keys[(*job[:-1],"pose"),f]
        if any(r[x]!=q[x] for x in ("checkpoints","engine_accept","strict","calls","early_cited")):
            print("different from turn-only",k)
    return counts


def launch(folder,resume):
    if digest(Path("docs/FLEXED_V8_RECOVER_NOTICES_PROTOCOL.md"))!=LOCK:
        raise ValueError("Re-register changed accounting")
    folder.mkdir(exist_ok=resume,parents=True)
    p=folder/"results.jsonl"
    rows=lines(p) if resume else []
    schedule=list(scheduled())
    for r,(job,f) in zip(rows,schedule):
        if tuple(r[k] for k in ("block","form","event","phase","method"))!=job or r["fault"]!=f:
            raise ValueError("Wrong checkpoint")
    if len(rows)<len(schedule):
        interp=engine()
        try:
            with p.open("a" if resume else "x") as out:
                for job,f in schedule[len(rows):]:
                    sub=folder/(f or "extra")
                    # Same total budget. A program which saved a service
                    # before the notice keeps its advantage.
                    slots=4 if f=="slots" else 6
                    row=trial(sub,job,interp,fault=f,slots=slots)
                    print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=out,flush=True)
        finally:
            interp.close()
    rows=lines(p)
    counts=verify(rows)
    save(folder/"report","FAULTS",rows)
    print(len(rows),digest(p))
    for k,v in counts.items():
        print(k,v)


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("folder",type=Path)
    a.add_argument("--resume",action="store_true")
    options=a.parse_args()
    launch(options.folder,options.resume)
