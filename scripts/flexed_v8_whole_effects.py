"""Matched action/ordering interventions. No policy receives a future mask or clock."""
from argparse import ArgumentParser
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from scripts import flexed_v8_whole_trial as main
from scripts.flexed_v8_whole_trial import train,method,lab,digest
from scripts.flexed_v8_slot_series import identity,sealed,run

LOCK="418e506bbfedeb31e267f4da065b682c8a992211bbb6202b6d3755558f95af45"
BASE=train.HOME/"whole04.jsonl"
STILL=dict(disable_material=True,disable_forward=True,required_transit=False,
           keep_pending_order=True,keep_released_order=True,schedule_released=False)
FLAGS={
   "matched-original":dict(STILL,return_sweep=False),
   "matched-return":STILL,
   "single-original":dict(STILL,return_sweep=False),
   "single-return":STILL,
   "no-backup":dict(disable_material=True),
   "no-forward":dict(disable_forward=True,required_transit=False),
   "forward-first":dict(fixed_pending="forward-first"),
}
normal=lab.sim.parameters


@lru_cache(None)
def deployed():
    records,times=sealed(main.DATA,list(main.tasks()),main.signature())
    return {identity(r)[:-1]:r for r in records},times


def signature():
    if digest(Path("docs/FLEXED_V8_WHOLE_EFFECTS.md"))!=LOCK:
        raise ValueError("Changed controls")
    return sha256((LOCK+main.signature()+digest(main.DATA)+digest(Path(__file__))).encode()).hexdigest()


def tasks():
    for i,(key,observed) in enumerate(deployed()[0].items()):
        if key[-1] not in lab.sim.PHASES:
            continue
        names=list(FLAGS)
        for j in range(len(names)):
            treatment=names[(i+j)%len(names)]
            if treatment.startswith("single-") and observed["width"]==1:
                # No full survey can be factored on an unchanged named search
                # or on an opening that already hit the calculation limit.
                continue
            yield key+(treatment,)


@lru_cache(None)
def settings(mode):
    table={}
    for n,(cfg,menus,*others) in normal(80).items():
        before=menus["flexed"]
        after=dict(before.settings["policy"],**FLAGS[mode])
        alternate=replace(before,settings=dict(before.settings,policy=after))
        table[n]=cfg,dict(menus,flexed=alternate),*others
    return table


def schedule(arm,primary):
    # Only the width of the pre-existing opening intervention, never
    # the subsequent observation, flight or service, enters this arm.
    singles=arm.startswith("single-")
    def vote(p,f,s,c,o,scope,**kw):
        t0=perf_counter()
        original=tuple(p.follow)
        kw["intervention"]="survey" if primary==4 else "stream"
        q=main.standard(p,f,s,c,o,scope,**kw)
        q.update(original_follow=original)
        if singles and q.get("changed") and q["selected"]=="together":
            # The quoted stream proof is for the exact same deferred sweep.
            if not (scope.defer and p.delay and q["stream"]["ok"]):
                raise ValueError("No lawful deferred comparison")
            q.update(selected="each",proof=q["stream"],set_deferred=not p.collective,
                     program="deferred-single-control",changed=True)
        q["compute_s"]=perf_counter()-t0
        if q["compute_s"]>=o["compute_ms"]*.001:
            q.update(selected=q["preferred"],why="calculation-limit",changed=False)
            q.pop("set_deferred",None)
            q.pop("return_order",None)
        return q
    return vote


def evaluate(job):
    mode=job[-1]
    primary=deployed()[0][job[:-1]]["width"]
    def table(cut):
        if cut!=80:
            raise ValueError("Clock from the wrong cohort")
        return settings(mode)
    with patch.object(lab.sim,"parameters",table),patch.object(method,"quote",schedule(mode,primary)):
        v=train.execute(job,lab.charge)
    if v["complete"]:
        target=1 if mode.startswith("single-") else primary
        if ((mode in ("no-backup",) or mode in FLAGS and FLAGS[mode].get("disable_material")) and v["P"]
             or FLAGS[mode].get("disable_forward") and v["G"]):
            raise ValueError("Removed action was used")
        v["matched"]=v["width"]==target
        if mode.startswith(("single-","matched-")) and primary==4:
            released=[q for g in v["observed"] for q in g if q.startswith("D")]
            order=v["initial"].get("return_order",v["initial"]["original_follow"])
            v["matched"]&=released==[k for k in order if k in released]
            v["matched"]&=v["observed"][:(1 if target==4 else 4)]==(
                        [list(lab.probe.source.PREFIX)] if target==4 else [[k] for k in lab.probe.source.PREFIX])
    return v


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    run(BASE,tasks,evaluate,signature,a.workers)
