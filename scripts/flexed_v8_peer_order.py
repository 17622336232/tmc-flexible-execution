"""Generous physical-order control for the two recorded interpreters."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from math import fsum
from pathlib import Path
from unittest.mock import patch
from scripts import flexed_v8_role_report as role
from scripts import flexed_v8_ordinal as base
from scripts import flexed_v8_reverse_control as rewrite
from scripts.flexed_v8_catalog_trial import past, train, run, digest, sealed, identity
from scripts.flexed_v8_shift_report import weights

LOCK = "7e3f4a57e9d2b671ca0addbdcf2160d11212d34480d6873b299b44d8e2f53e65"
TARGET = train.HOME/"return-comparator01.jsonl"
probe = base.environment.probe
sim = probe.sim
PEERS = ("srdrone","typefly")


@lru_cache(None)
def supported():
    result = set()
    for n,(cfg,menus,_,__,___,programs) in sim.parameters(80).items():
        frame = menus["flexed"].settings["timing_scope"]
        if not frame or not frame.independent_follow or not frame.defer:
            continue
        for name in PEERS:
            if "reverse-"+name in programs:
                result.add((n,"reverse-"+name))
    if not result:
        raise ValueError("No authorized comparator")
    return result


def tasks():
    for place in probe.positions():
        for key in base.environment.held():
            for name in PEERS:
                if (place[0],"reverse-"+name) in supported():
                    yield place+("base/"+key,"reverse-"+name)


def signature():
    if digest(Path("docs/FLEXED_V8_ORDER_SENSITIVITY.md"))!=LOCK:
        raise ValueError("Changed comparator plan")
    return past.manifest([LOCK,base.signature(),digest(base.TARGET),digest(Path(rewrite.__file__)),
                          digest(Path(__file__)),sorted(supported())])


def evaluate(job):
    n,m,f,phase,arm = job
    ticks = []
    if (n,arm) not in supported():
        raise ValueError("Unsupported application")
    interpreter = probe.interpret(arm.split("-")[1])
    camera = probe.driven(sim.Instrument,n,phase,ticks)
    with patch.object(sim,"Instrument",camera), \
         patch.object(probe,"clock",lambda label,task,group,history:base.ordinal(task,label,group,history)):
        r = sim.trial((n,m,f,"ordinary",arm),interpreter,table=sim.parameters(80))
    return dict(r,phase=phase,clock_receipts=ticks)


def check(candidate, original):
    if not candidate["complete"]:
        return
    def duties(record):
        return sorted(tuple(g) for g in record["observed"])
    if (not candidate["reviewed"] or candidate["actual_requests"] or candidate["legs"][-1]!="H"
            or not original["complete"] or candidate["observed"][0]!=original["observed"][0]
            or len(original["observed"][0])!=4 or duties(candidate)!=duties(original)
            or candidate["calls"]!=original["calls"] or candidate["shots"]!=original["shots"]
            or not base.same(candidate) or not base.same(original)
            or abs(candidate["wait"]-original["wait"])>1.e-5):
        raise ValueError("Reordering changed the work or service")


def analysis():
    data,wall = sealed(TARGET,list(tasks()),signature())
    ordinary = role.fair.verified()[0]
    gated = {identity(v)[:-1]:v for v in role.checked()[0] if v["arm"]=="shape-80"}
    lookup = {identity(v):v for v in data}
    weights_by_task = {n:Counter(v) for n,v in sim.design().items()}
    sources = {k:c[0] for k,c in base.environment.held().items()}
    report = []
    for n in (0,*sorted(weights_by_task)):
        keys = [k for k in ordinary if n in (0,k[0])]
        if not keys:
            continue
        mass = weights(keys,weights_by_task,sources)
        for a in PEERS:
            new = {}
            changed = 0
            for k in keys:
                nominal = ordinary[k][a]
                if (k[0],"reverse-"+a) not in supported():
                    new[k] = nominal
                else:
                    r = lookup[k+("reverse-"+a,)]
                    check(r,nominal)
                    new[k] = r
                    changed += 1
            def cost(v):
                return v["elapsed"] if v["complete"] else 720.
            def avg(fn):
                return fsum(mass[k]*fn(k) for k in keys)
            ordered = avg(lambda k:cost(new[k]))
            standard = avg(lambda k:cost(ordinary[k][a]))
            liberal = avg(lambda k:new[k]["best_first_s"] if new[k]["complete"] else 720.)
            report.append(dict(task=n,peer=a,rows=len(keys),replaceable=changed,
                success=sum(v["complete"] for v in new.values()),
                standard_s=standard,return_s=ordered,lead_bound_s=liberal,order_gain=standard-ordered,
                less_ideal_s=ordered-avg(lambda k:cost(ordinary[k]["flexed"])),
                less_role_s=ordered-avg(lambda k:cost(gated[k]))))
    return report,wall


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--report",type=Path)
    a=p.parse_args()
    if a.report:
        records,time = analysis()
        print(*records[:2],sep="\n")
        train.save(a.report,"ORDER",records)
        train.save(a.report,"TIME",time)
    else:
        run(TARGET,tasks,evaluate,signature,a.workers)
