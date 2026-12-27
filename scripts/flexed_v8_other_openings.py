"""Test transfer to another set of the seven real program openings.

Offline only. The original controller issues free responses to changing
observations and cannot be re-simulated by reusing them.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from research.flexed_v8 import paired_choice
from research.flexed_v8.mission_policy import install,load_data
from research.flexed_v8.connection import SimulatedOpening
from research.flexed_v8.scalar_history import matched
from scripts import flexed_v8_field_protocol as field
from scripts import flexed_v8_live_slots as slots
from scripts import flexed_v8_matched_programs as strategy
from scripts import flexed_v8_integrated_trials as sim
from scripts import flexed_v8_paired_programs as experiment
from scripts.flexed_v8_mission_protocol import PACK,PACK_HASH,read,digest,BASE
from scripts.flexed_v8_joint_protocol import study
from scripts.flexed_v8_mission_transfer import opening,entry,lines,save
from scripts.flexed_v8_integrated_report import compare,controls


ARMS=("flexed","deployed","independent",*sim.PAPERS)
LOCK="dbdc8be6bbcddc00334e045864b8e05ec204ef7e5299088a4622ab8b2fe8ea41"
PROC=None


def tasks():
    design=sim.design()
    for n in field.GROUPS:
        for k,(mask,fixture,t) in enumerate(product(sorted(set(design[n])),
                sim.FIXTURES if n in sim.CAMPUS else ("",),sim.PHASES)):
            for i in range(len(ARMS)):
                yield n,mask,fixture,t,ARMS[(k+i)%len(ARMS)]


@lru_cache(None)
def prepared(n):
    j=field.GROUPS.index(n)
    i=field.SOURCES[j]
    primary=study(i)
    target,menus,_,scale,stops,_=sim.parameters(87)[n]
    if any(primary[k]!=target[k] for k in ("transfer","execution_scope","local_photography",
                            "count","per_arm","per_request","motion_budget","deadline","model","effort")):
        raise ValueError("Incompatible task")
    cfg=dict(target,instruction=primary["instruction"])
    channels=field.common_controls(cfg,field.old(i))
    if (cfg["instruction"]!=target["instruction"] and
            not getattr(channels["inspection"],"single_target",False)):
        raise ValueError("Different question")
    if digest(PACK)!=PACK_HASH:
        raise ValueError("Different prior")
    history=field.calibrate(target,slots.mission_costs(target,slots.prior(i,read(field.BANK))),None)
    raw=load_data(read(PACK))
    options={m:install(cfg["instruction"],m,channels,history,raw)
             for m in ("flexed",)+sim.PAPERS}
    if any(w.settings["policy"]["scalar_shapes"]!=matched(w.history["scalar_bank"],4)
           for w in options.values()):
        raise ValueError("Changed camera role")
    if (cfg==target and any(w.history!=menus[m].history or w.settings!=menus[m].settings
                               for m,w in options.items())):
        raise ValueError("Different deployment")
    scripts={m:entry(i,m,protocol=study) for m in sim.PAPERS}
    start=entry(i,"flexed",protocol=study)
    ep=BASE/primary["id"]
    first=lines(ep/"flexed/private/robot/model_calls.jsonl")[0]
    stamp=opening(first)
    if not stamp:
        raise ValueError("Missing opening event")
    links=[digest(ep/m/"digests.json") for m in ("flexed",)+sim.PAPERS]
    return (cfg,options,start,scale,stops,scripts),SimulatedOpening(stamp[1]),channels,links


def key():
    if digest(Path("docs/FLEXED_V8_OTHER_OPENINGS.md"))!=LOCK:
        raise ValueError("Not predeclared")
    identifiers=[x for n in field.GROUPS for x in prepared(n)[3]]
    return sha256("".join([LOCK,PACK_HASH,digest(Path(__file__)),experiment.plan()[3]]+identifiers)
                  .encode()).hexdigest()


def cell(job):
    global PROC
    n,mask,fixture,phase,method=job
    data,signal,settings,_=prepared(n)
    if method=="typefly" and PROC is None:
        PROC=sim.engine()
        Finalize(None,PROC.close,exitpriority=10)
    def control(c):
        if c!=data[0]:
            raise ValueError("Incorrect scope")
        return dict(settings,policy=dict(settings["policy"]))
    def protocol(k):
        if k!=n:
            raise ValueError("Different program")
        return data[0]
    def decide(*args,**kwargs):
        return strategy.decide(*args,**kwargs,strict=method=="independent")
    fn=decide if method in ("flexed","independent") else paired_choice.first_batch
    arm=method if method in sim.PAPERS else "flexed"
    with patch.object(sim,"signal",lambda k:signal),patch.object(slots,"controls",control), \
         patch.object(sim.simulator,"study",protocol),patch.object(paired_choice,"first_batch",fn):
        r=sim.trial((n,mask,fixture,phase,arm),PROC,table={n:data})
    return dict(r,arm=method,origin=field.SOURCES[field.GROUPS.index(n)])
def run(target):
    start=perf_counter()
    signature=key()
    agenda=list(tasks())
    with get_context("fork").Pool(2) as pool,target.open("x") as f:
        load=perf_counter()
        for i,(job,row) in enumerate(zip(agenda,pool.imap(cell,agenda,chunksize=5)),1):
            if sim.identity(row)!=job or row["actual_requests"]:
                raise RuntimeError("Changed experiment")
            print(json.dumps(dict(row,build=signature),allow_nan=False),file=f,flush=True)
            if not i%500:
                print("observations",i,flush=True)
    end=perf_counter()
    with Path(str(target)+".times").open("x") as f:
        print(json.dumps(dict(build=signature,rows=len(agenda),load=load-start,run=end-load,
                    total=end-start,digest=digest(target))),file=f)


def review(target,prefix):
    records=lines(target)
    stamp=lines(Path(str(target)+".times"))
    if (len(stamp)!=1 or stamp[0]["digest"]!=digest(target) or key()!=stamp[0]["build"]
             or any(x["build"]!=stamp[0]["build"] for x in records)):
        raise ValueError("Incomplete trajectory set")
    initial=list(controls(records,schedule=tasks,treatments={k:{} for k in ARMS[:3]}))
    failed=Counter((x["task"],x["arm"],x.get("reason","unknown"))
                   for x in records if not x["complete"])
    print("failure or unsupported",failed.most_common(10),"visibility",
               sum(r["without_overrun"]>1 for r in initial))
    missing={sim.identity(r)[:-1] for r in records if not r["complete"]}
    combined=[q for q in records if sim.identity(q)[:-1] not in missing]
    rows=[]
    for label,group in (("all",records),("shared",combined)):
        if not group:
            continue
        for v in compare(group,modes=ARMS,reverse=()):
            if v["weight"]=="design" and (v["clock"]=="all" or not v["task"]) or (
                    v["weight"]=="uniform" and not v["task"] and v["clock"]=="all"):
                rows.append(dict(v,coverage=label,opening=v["task"]-7 if v["task"] else 0))
            if not v["task"] and v["weight"]=="design" and v["clock"]=="all":
                print(label,v["arm"],v["rows"],v["delivered"],round(v["total_s"],3),
                      v["clipped"],v["sparse"],v["missing"])
    save(prefix,"TIME",stamp)
    save(prefix,"COMPARISON",rows)
    save(prefix,"COVERAGE",[dict(arm=a,opening=n-7,task=n,
         requested=sum(q["task"]==n and q["arm"]==a for q in records),
         incomplete=sum(v for (k,m,_),v in failed.items() if (k,m)==(n,a)),
         supported=sum(q["task"]==n and q["arm"]==a for q in combined))
         for n,a in product(field.GROUPS,ARMS)])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("target",type=Path)
    p.add_argument("--read",type=Path)
    a=p.parse_args()
    if a.read:
        review(a.target,a.read)
    else:
        run(a.target)
