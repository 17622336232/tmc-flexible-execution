"""Symmetric service assignment, independent of the order of physical visits."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from scripts import flexed_v8_recent_report as sequence
from scripts import flexed_v8_shift_report as earlier
from scripts.flexed_v8_recent_trial import hot, normal, train, past, environment, method
from scripts.flexed_v8_slot_series import run,digest,identity,sealed

LOCK = "f121f8c663a415536633e3c4ba6444011139879e0ffcc98f6cfa111484ab062a"
TARGET = train.HOME/"ordinal01.jsonl"
MODES = ("flexed","srdrone","typefly","survey","stream")
STATES = ("cold","hot","srdrone","typefly","survey")
USER = ("flexed","cold","hot")


def ordinal(n,phase,group,prior):
    """Use only type and ordinal at the sensor. No method or chosen site price."""
    stress,key = phase.split("/")
    _,single,whole = environment.held()[key]
    primary = sum(sum(x.startswith("S") for x in row) for row in prior)
    if all(q.startswith("D") for q in group):
        return environment.ordinary("ordinary",n,group,prior)
    if not all(q.startswith("S") for q in group) or len(group) not in (1,4) or primary+len(group)>4:
        raise ValueError("Unpriced operation")
    d,u = whole if len(group)==4 else single[primary]
    return environment.prices.shift(d,u,stress,group)


def same(r):
    for j,(g,d,w,h) in enumerate(r["clock_receipts"]):
        if (d,w,h)!=ordinal(r["task"],r["phase"],g,r["observed"][:j]):
            return False
    return True


@lru_cache(None)
def defined():
    old = earlier.inspect()[0]
    completed,_ = sequence.albums()
    rows = {}
    for k,cell in old.items():
        if k[3].startswith("base/"):
            for a in MODES:
                rows[k+(a,)] = cell[a]
        else:
            for a in STATES:
                rows[k+(a,)] = completed[k][a]
    if len(rows)!=7350 or any(k[:-1]!=identity(r)[:-1] or r["actual_requests"] for k,r in rows.items()):
        raise ValueError("Missing controlled responses")
    affected = {(k[0],k[-1]) for k,r in rows.items() if not same(r)}
    return rows,affected


@lru_cache(None)
def tables():
    t = hot.bank.extended()[0]
    return {"flexed":t["base"],"cold":t["group-slow"],"hot":hot.compiled()[0]}


def tasks():
    tables()
    cases,affected = defined()
    for k in cases:
        if k[-1]=="flexed" or (k[0],k[-1]) in affected:
            yield k


def signature():
    if digest(Path("docs/FLEXED_V8_ORDINAL.md"))!=LOCK:
        raise ValueError("Unknown service convention")
    return past.manifest([LOCK,sequence.run.signature(),digest(sequence.run.TARGET),
                         digest(environment.TARGET),digest(normal.TARGET),
                         digest(sequence.earlier.trial.TARGET),digest(Path(__file__))])


def evaluate(job):
    arm = job[-1]
    if arm in USER:
        sheet = tables()[arm]
        with patch.object(method,"quote",normal.schedule(sheet)),past.without_opening_clock():
            result = train.execute(job,ordinal)
        return dict(result,input_history=sheet.observed)
    if arm in ("srdrone","typefly"):
        with patch.object(environment.probe,"clock",lambda name,n,g,past:ordinal(n,name,g,past)):
            return environment.probe.evaluate(job)
    if arm in method.ARMS:
        with patch.object(environment,"charge",ordinal):
            return environment.evaluate(job)
    raise ValueError("Unknown deployment method")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    args = p.parse_args()
    run(TARGET,tasks,evaluate,signature,args.workers)
