"""Post hoc negative controls on all registered opportunities. Offline only."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from research.flexed_v8.material_execution import MaterialWork
from scripts import flexed_v8_compression_lab as lab
from scripts.flexed_v8_slot_series import first,probe,digest,identity,run,sealed
from scripts.flexed_v8_slot_report import as_transfer,validate

LOCK="eec97a7ffb45803bd615d56a429f06855cff039f317f4c6b2b2c2b8ecf328994"
HOME=first.HOME
TRANSIT=HOME/"slots01.jsonl"
TRIAL=HOME/"receipt01.jsonl"


def signature():
    if digest(Path("docs/FLEXED_V8_SLOT_CONTROLS.md"))!=LOCK:
        raise ValueError("Control changed")
    return sha256((LOCK+lab.signature()+digest(Path(__file__))+digest(TRANSIT)+digest(TRIAL)).encode()).hexdigest()


@lru_cache(None)
def previous():
    x=lab.series.signature(archived_launcher=HOME/"slots01-launcher.py")
    old,_=sealed(TRANSIT,list(probe.tasks()),x)
    validate(old,list(probe.tasks()))
    policy,_=sealed(TRIAL,list(lab.tasks()),lab.signature())
    return {identity(r):r for r in old+policy}


def joined(r):
    return [v["step"] for v in r.get("compression",()) if v["selected"]=="join"]


def tasks():
    lab.support()
    for job,r in previous().items():
        if (job[-1] in probe.METHODS and job[3].startswith("timed-") and as_transfer(r["observed"])):
            yield job
        if job[-1]=="responsive" and joined(r):
            yield job
            yield job[:-1]+("frozen",)


def no_foreign(normal):
    def clocks(phase,n,group,past):
        restored=group[0][0]=="S" and any(g[0][0]=="D" for g in past)
        return normal("ordinary" if restored else phase,n,group,past)
    return clocks


def monitor(base,events,block_final=False):
    def quote(work,*args,**kwargs):
        q,expires=base(work,*args,**kwargs)
        log=dict(step=work.loop.step,sites=list(work.group),at=q.get("at"),
                 known=sorted(work.book.facts),selected=q["selected"],reason=q["why"],
                 compute_s=q["compute_s"],setup_s=q.get("setup_s"),
                 excluded={k:v.get("excluded") for k,v in q.get("scores",{}).items() if v.get("excluded")})
        log["window"]=("quote-window-ended" in log["excluded"].values()
                       or "calculation-limit" in log["excluded"].values() or q["why"]=="calculation-limit")
        if block_final and work.plan.order[-1] in work.group:
            q=dict(q,selected="W",why="hold-final-control",delayed=work.delayed)
            log["blocked"]=True
        events.append(log)
        return q,expires
    return quote


def evaluate(job):
    if job[-1] in probe.METHODS:
        with patch.object(probe,"clock",no_foreign(probe.clock)):
            r=probe.evaluate(job)
        return dict(r,study="interleaved")
    log=[]
    with patch.object(MaterialWork,"quote",monitor(MaterialWork.quote,log,True)):
        r=lab.evaluate(job)
    return dict(r,study="hold-last",quotes=log)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=3)
    opts=p.parse_args()
    run(opts.output,tasks,evaluate,signature,opts.workers)
