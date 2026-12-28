"""Apply only pre-evaluation timing and cost tables to unedited GPT programs."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from scripts import flexed_v8_whole_training as train
from scripts.flexed_v8_whole_training import method,lab,run,digest

DATA=train.HOME/"whole03.jsonl"


def signature():
    return sha256((train.signature()+digest(train.FIXED)+digest(Path(__file__))).encode()).hexdigest()


def tasks():
    # All six eligible pre-evaluation schedules made the same forecast.
    # Test it rather than claiming superiority over the identical rule.
    profiles,report,_=train.trained()
    if len(profiles)!=6 or any(v["selected"]!="survey" for v in report):
        raise ValueError("Different pre-evaluation decision; recalculate the separate always control")
    return (v[:-1]+("flexed",) for v in lab.tasks() if v[-1]=="responsive")


standard=method.quote


def action(profiles):
    def dispatch(p,f,s,c,o,scope,**kw):
        start=perf_counter()
        key=method.binding(p,scope,o,c.goals)
        kw["profile"]=profiles.get(key)
        result=standard(p,f,s,c,o,scope,**kw)
        result["history_matched"]=key in profiles
        result["compute_s"]=perf_counter()-start
        if result["compute_s"]>=o["compute_ms"]*.001:
            result.update(selected=result["preferred"],why="calculation-limit",changed=False)
            result.pop("return_order",None)
        return result
    return dispatch


def evaluate(job):
    profiles=train.trained()[0]
    with patch.object(method,"quote",action(profiles)):
        row=train.execute(job,lab.charge)
    return row


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    run(DATA,tasks,evaluate,signature,a.workers)
