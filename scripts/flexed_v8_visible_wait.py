"""Interventions at the ordinary feasibility boundary, using visible facts only."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from research.flexed_v8 import material_execution as actions
from scripts import flexed_v8_role_support as role
from scripts.flexed_v8_role_support import deployment, measured, train, method, past, digest, run

LOCK = "f2cffe8557aa02b9ce69cbb7d405465666a281e791e883e6eb558252372d329a"
OUTPUT = train.HOME/"visible-wait01.jsonl"
NAMES = ("necessary","forward-first")
select = actions.select


def rule(name, audit):
    if name not in NAMES:
        raise ValueError("Unexpected pending comparison")
    def apply(plan,facts,later,frame,schema,costs,opt,age,allowed,**kw):
        if opt.get("fixed_pending"):
            raise ValueError("Nested intervention")
        # Do not change the opening offer or access the evaluation camera.
        q = select(plan,facts,later,frame,schema,costs,dict(opt,fixed_pending=name),
                   age,allowed,**kw)
        at = (plan.order,plan.follow,plan.next(facts,later),sorted(facts.items()),
              later,frame.at,frame.sends,sorted(allowed),kw.get("stored"),kw.get("remote"))
        audit.append(dict(state=past.manifest(at),selected=q["selected"],target=q.get("target"),
                          cause=q["why"],joint=q.get("proof",{}).get("ok",False)))
        if q["selected"]!="W" and not audit[-1]["joint"]:
            raise ValueError("No movement certificate")
        return q
    return apply


@lru_cache(None)
def prepare():
    return role.compile_at(80)[0]


def jobs():
    prepare()
    for i,loc in enumerate(measured.environment.probe.positions()):
        for j,key in enumerate(measured.environment.held()):
            for k in range(len(NAMES)):
                yield loc+("base/"+key,NAMES[(i+j+k)%2])


def signature():
    if digest(Path("docs/FLEXED_V8_VISIBLE_WAIT.md"))!=LOCK:
        raise ValueError("Different visible-control agreement")
    return past.manifest([LOCK,prepare().observed,role.signature(),digest(role.TARGET),
                          digest(Path(__file__)),digest(Path(actions.__file__))])


def evaluate(job):
    audit=[]
    controller = deployment.schedule(prepare())
    with patch.object(method,"quote",controller),past.without_opening_clock(), \
            patch.object(actions,"select",rule(job[-1],audit)):
        v = train.execute(job,measured.ordinal)
    return dict(v,observed_checks=audit,input_history=prepare().observed)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    run(OUTPUT,jobs,evaluate,signature,args.workers)
