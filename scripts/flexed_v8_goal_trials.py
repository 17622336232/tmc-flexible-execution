"""Separate an informed approach from subsequent adjustment while waiting."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch

from research.flexed_v8.conditional_choice import Prefix,candidates,reserve,local_order
from research.flexed_v8 import material_execution
from scripts.flexed_v8_first_goal import SITES,REGISTER,initial,root,read,lines,digest
from scripts.flexed_v8_connected_flights import (engine,installed,filled,sensor,Camera,
                                                Instrument,execute,PHASES)

ARMS=("automatic","W","P","G","srdrone","typefly","same-srdrone","same-typefly")


def same_start(programs,order):
    """Bijective skill renaming. Preserve the original tree guards, first
    stream lead, return, per-station pairing and early completion checks.
    """
    if len(order)!=len(SITES) or set(order)!=set(SITES):
        raise ValueError("Not a permutation")
    mapping=dict(zip(SITES,order))
    mapping.update({"D"+k[1:]:"D"+v[1:] for k,v in zip(SITES,order)})
    p=deepcopy(programs["srdrone"])
    for node in p.iter():
        if "name" in node.attrib:
            name=node.attrib["name"]
            node.set("name",mapping.get(name,name))
    code,lead=programs["typefly"]
    def rename(v):
        return re.sub(r"'([SD][0-9]+)'",lambda m:"'"+mapping[m[1]]+"'",v)
    result=[rename(line) for line in code]
    return dict(programs,**{"same-srdrone":p,"same-typefly":(result,lead)})


def project(old,mode):
    """Hold only one action when a legal choice exists. No knowledge
    of the target, number of positives, future timing or camera output.
    """
    if mode not in ("W","P","G"):
        raise ValueError("Unknown initial control")
    def choose(plan,facts,later,frame,schema,costs,options,age,allowed,*,stored=(),until=None,remote=None):
        group=plan.next(facts,later)
        if facts or group!=plan.order[:1] or remote is not None or stored:
            return old(plan,facts,later,frame,schema,costs,options,age,allowed,
                       stored=stored,until=until,remote=remote)
        ready=(plan.named and plan.advance and frame.at==group[0] and
               getattr(schema,"single_target",False) and frame.pending)
        if not ready:
            raise ValueError("Unsupported control decision")
        worlds=tuple(plan.active_bits(facts))
        tours=tuple(plan.route(facts,w,later) for w in worlds)
        choices=candidates(plan,group,facts,tours,allowed,frame.at,later,stored,options)
        ref=Prefix("W",(),later)
        proof=reserve(set(tours),frame,costs.goals,options,ref,stored,until=until)
        result=dict(selected="W",alternatives=[q.label for q in choices],
                    proof=proof,why="held-original",delayed=later,elapsed=age)
        if mode=="W" or not proof["ok"]:
            return result
        eligible=[c for c in choices if c.mode==mode and c.later==later and not c.follow
                  and not c.released_first and len(c.visits)==1]
        if len(eligible)!=1:
            return dict(result,why="no-unique-permitted-option")
        alt,=eligible
        future=local_order(plan,group,alt,options)
        routes={future.route(facts,x,alt.later) for x in worlds}
        cert=reserve(routes,frame,costs.goals,options,alt,stored,until=until)
        if not cert["ok"] or until is not None and perf_counter()>=until:
            return dict(result,why="joint-resource-limit")
        return dict(result,selected=alt.label,proof=cert,reference=proof,why="held-prefix",
                    target=alt.visits[0],visits=alt.visits)
    return choose


@lru_cache(None)
def setup():
    if digest(Path("docs/FLEXED_V8_FIRST_GOAL_PROTOCOL.md"))!=REGISTER:
        raise ValueError("Changed control protocol")
    # Build the decision from first move and its authorized order only.
    # The archive's later labels do not enter the event controller.
    parts,stops,options,programs=installed(84,filled())
    folder=root(84)/"flexed"
    path="private/robot/model_calls.jsonl"
    if digest(folder/path)!=read(folder/"digests.json")[path]:
        raise ValueError("Changed opening")
    with (folder/path).open() as f:
        row=json.loads(f.readline())
    if row["output"]!=parts[2] or row["input"]["records"]:
        raise ValueError("Missing native delegation")
    a=initial("flexed",parts[2],row["input"]["scene_conditions"]["service_poses"])
    order=(a,)+tuple(k for k in SITES if k!=a)
    if parts[2].get("work",{}).get("sweep"):
        raise ValueError("Do not rewrite a prescribed order")
    return parts,stops,options,same_start(programs,order)


def agenda(arms=ARMS):
    for j,(i,condition,clock) in enumerate(product(range(4),"01",PHASES)):
        mask="".join(str(int(k==i)) for k in range(4))
        fixture=condition*4
        for offset in range(len(arms)):
            yield mask,fixture,clock,arms[(offset+j)%len(arms)]


def single(job,interp,*,params=None,options=None,adjust=None,expected=("S2","S1","S3","S4")):
    m,g,t,a=job
    params=setup() if params is None else params
    proof={}
    moves=[]
    pending=[]
    def install(stack,robot):
        previous=robot.log
        def log(kind,**kw):
            if kind=="pair-delegation" and kw["accepted"]:
                moves.extend(kw["order"])
            if kw.get("stage")=="pending":
                pending.append(dict(step=kw["step"],at=kw["at"],chosen=kw["selected"],
                    options=kw.get("alternatives",[]),reason=kw.get("why"),
                    certified=bool(kw.get("proof",{}).get("ok")),prediction=kw.get("first_goal"),
                    support=kw.get("blocks"),roster=kw.get("roster"),broader=kw.get("roster_blocks"),
                    unsent=kw.get("roster_unsent"),same_position=kw.get("roster_exact"),
                    scores=kw.get("scores")))
            return previous(kind,**kw)
        stack.enter_context(patch.object(robot,"log",log))
        if a in ("W","P","G"):
            stack.enter_context(patch.object(material_execution,"select",project(material_execution.select,a)))
        if adjust:
            adjust(stack,robot)
    try:
        camera,instrument=(sensor(parent,m,g,proof) for parent in (Camera,Instrument))
        method=a if a in params[3] else "automatic"
        result=execute(params,m,t,method,interp,camera=camera,instrument=instrument,install=install,
                      extra=dict(initial_pair=True,**(options or {})))
        if result["complete"]:
            if (not proof.get("reviewed") or result["legs"][-1]!="H" or result["calls"]>14 or
                    result["travel"]>240 or result["elapsed"]>720. or
                    result["calls"]!=len(proof["observed"])+1):
                raise ValueError("No independent terminal confirmation")
            if a not in params[3] and tuple(moves)!=expected:
                raise ValueError("Changed controller order")
            if any(v["chosen"]!="W" and not v["certified"] for v in pending):
                raise ValueError("Uncertified adjustment")
    except (ValueError,KeyError,RuntimeError,AssertionError,TimeoutError,IndexError) as e:
        result=dict(complete=False,kind=type(e).__name__,reason=str(e)[:180])
    result.update(proof)
    result.update(order=moves,pending=pending,mask=m,fixture=g,phase=t,arm=a,actual_requests=0)
    return result


def key(d):
    return tuple(d[k] for k in ("mask","fixture","phase","arm"))


def main(path,resume):
    path.parent.mkdir(parents=True,exist_ok=True)
    setup()
    cells=list(agenda())
    old=lines(path) if resume else []
    if [key(v) for v in old]!=cells[:len(old)]:
        raise ValueError("Changed registration")
    if len(old)<len(cells):
        interpreter=engine()
        try:
            with path.open("a" if resume else "x") as out:
                for job in cells[len(old):]:
                    print(json.dumps(single(job,interpreter),allow_nan=False),file=out,flush=True)
        finally:
            interpreter.close()
    data=lines(path)
    print(digest(path),Counter((v["arm"],v["complete"]) for v in data))
    print(Counter(v.get("reason") for v in data if not v["complete"]))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    main(a.path,a.resume)
